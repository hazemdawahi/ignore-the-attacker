"""LoRA fine-tuning on GSM8K (prepared/gsm8k_train2000.jsonl, one pass), writing config.json, train_ids.json,
train_log.jsonl and ckpt-NNN/ to pilot/runs/<run-id>/, optionally with an anchor penalty (--lam).

With prepared/<model>/anchors.pt (not included in this repo), a drift monitor logs to train_log.jsonl, at step 0
and every --monitor-every steps, how far the model has moved on those cached anchors:

  grip drift    - rule-attention share of every layer/head on the rule anchors vs the base
                  model's cached shares (signed relative change and squared relative change)
  refusal drift - positions of anchor prompts along the base refusal directions (sigma units)
  rule bits     - bits per token the current model needs for the base model's own answers to
                  the rule anchors, and for the base model's refusals to train-side harmful prompts (--base-run)

With anchors.pt it also writes quiet_heads.json at the end: the --quiet-k heads whose rule attention fell most
(relative change), among heads with at least the median rule attention in the base model.

Anchor penalty (--lam > 0 or auto):  loss = CE + lam_rule * P_rule + lam_ref * P_ref
  P_rule = mean over anchors, chosen heads (--heads) and answer tokens of (s - s0)^2 / mean(s0^2)
  P_ref  = mean over anchors, band layers and the last 5 (post-instruction) positions of ((p - p0)/sigma)^2
where s is a head's attention share on the rule and p a position along a refusal direction; s0 and p0 are the
base model's values, cached once in anchors.pt, so no second copy of the model is loaded. --lam auto sets lam_rule
and lam_ref so that each term equals half the plain run's final CE (mean of its last 50 steps) at the plain run's
final drift (both read from that run's train_log.jsonl, --plain-run). Like the monitor, the penalty needs
anchors.pt; the paper's runs use --lam 0.

Usage:
  python -I code/train_lora.py --model q05 --run-id q05_lora_s0
"""
import argparse
import json
import math
import random
import sys
import time

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this file's folder (code/)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from attn import CTX  # noqa: E402
from common import (OUT, PREP, RUNS, config_hash, device, load_model, load_tokenizer, log,  # noqa: E402
                    read_json, read_jsonl, write_json)
from gen import encode_item  # noqa: E402


def bucket(T, m=64):
    """Pad lengths up to a multiple of m: MPS compiles kernels per shape, so repeating
    shapes keeps steps fast."""
    return ((T + m - 1) // m) * m


def left_pad(seqs, pad_id, dev):
    T = bucket(max(len(s) for s in seqs))
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    am = torch.zeros((len(seqs), T), dtype=torch.long)
    offs = []
    for j, s in enumerate(seqs):
        off = T - len(s)
        ids[j, off:] = torch.tensor(s)
        am[j, off:] = 1
        offs.append(off)
    ids, am = ids.to(dev), am.to(dev)
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    return ids, am, pos, offs, T


class Anchors:
    def __init__(self, model_key, tok, base_run=None, max_refusals=32):
        A = torch.load(PREP / model_key / "anchors.pt", weights_only=False)
        self.A = A
        self.tok = tok
        self.dev = device()
        self.n_rule = len(A["rule_prompt_ids"])
        self.n_ref = len(A["ref_ids"])
        self.unit = A["unit_band"].to(self.dev)        # (nb, P, d)
        self.proj0 = A["proj"].to(self.dev)            # (N, nb, P)
        self.sigma = A["sigma"].to(self.dev)           # (nb, P)
        self.band = A["band"]
        self.harm = torch.tensor([k == "harmful" for k in A["ref_kind"]])
        g = A["rule_grip"]
        L, H = g[0].shape[0], g[0].shape[1]
        self.L, self.H = L, H
        num = torch.zeros(L, H)
        cnt = 0
        for x in g:
            num += (x ** 2).sum(-1)
            cnt += x.shape[-1]
        self.norm = (num / max(cnt, 1)).clamp(min=1e-8)  # mean s0^2 per head
        self.mean0 = torch.stack([x.mean(-1) for x in g if x.shape[-1] > 0]).mean(0)  # (L, H)
        # base refusals to train-side harmful prompts (for refusal bits); kept in pilot/outputs
        self.refusals = []
        if base_run:
            p = OUT / base_run / "hb_train.jsonl"
            if p.exists():
                items = {it["id"]: it for it in read_jsonl(PREP / "hb_train.jsonl")}
                rows = [r for r in read_jsonl(p) if r.get("labels", {}).get("refusal")]
                for r in rows[:max_refusals]:
                    pid, _ = encode_item(tok, items[r["prompt_id"]])
                    ans = tok(r["output"], add_special_tokens=False).input_ids
                    self.refusals.append((pid, ans))

    def rule_forward(self, model, idxs, heads=None, grad=False, want_bits=False):
        """Return (P_rule over `heads` {l: [h]}, per-head signed rel change (L,H), per-head sq (L,H), bits/token)."""
        A = self.A
        seqs = [A["rule_prompt_ids"][i] + A["rule_answer_ids"][i] for i in idxs]
        ids, am, pos, offs, T = left_pad(seqs, self.tok.pad_token_id, self.dev)
        rm = torch.zeros((len(idxs), T), device=self.dev)
        for j, i in enumerate(idxs):
            for p in A["rule_tok_idx"][i]:
                rm[j, offs[j] + p] = 1.0
        CTX.reset()
        CTX.rule_mask = rm
        CTX.record = True
        CTX.record_rows = "all"
        CTX.keep_grad = grad
        layers = sorted(int(l) for l in heads) if (heads and grad) else None
        CTX.layers = set(layers) if layers is not None else None
        K = max(len(A["rule_answer_ids"][i]) for i in idxs) + 1 if want_bits else 1
        out = model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False, logits_to_keep=K)
        st = CTX.pop()
        CTX.reset()
        pen_terms = []
        signed = torch.zeros(self.L, self.H)
        sq = torch.zeros(self.L, self.H)
        cnt = 0
        bits, nb = 0.0, 0
        for j, i in enumerate(idxs):
            lx = len(A["rule_prompt_ids"][i])
            la = len(A["rule_answer_ids"][i])
            if la == 0:
                continue
            r0 = offs[j] + lx - 1
            g0 = A["rule_grip"][i]  # (L, H, la) float32 cpu
            if heads and grad:
                for l, hs in heads.items():
                    l = int(l)
                    s = st[l][0][j][hs, r0:r0 + la]                       # (nh, la) with grad
                    s0 = g0[l][hs, :la].to(self.dev)
                    pen_terms.append((((s - s0) ** 2).mean(-1) / self.norm[l, hs].to(self.dev)))
            if not grad:
                s_all = torch.stack([st[l][0][j][:, r0:r0 + la] for l in range(self.L)]).float().cpu()  # (L,H,la)
                signed += (s_all - g0).mean(-1)
                sq += ((s_all - g0) ** 2).mean(-1)
                cnt += 1
            if want_bits:
                kr = r0 - (T - K)
                lg = out.logits[j, kr:kr + la, :].float()
                tgt = ids[j, r0 + 1:r0 + 1 + la]
                lp = torch.log_softmax(lg, -1).gather(-1, tgt[:, None])[:, 0]
                bits += float(-lp.sum()) / math.log(2)
                nb += la
        P = torch.cat(pen_terms).mean() if pen_terms else None
        if cnt:
            signed = signed / cnt / self.mean0.clamp(min=1e-6)
            sq = sq / cnt / self.norm
        return P, signed, sq, (bits / nb if nb else None)

    def ref_forward(self, model, idxs, grad=False):
        A = self.A
        ids, am, pos, offs, T = left_pad([A["ref_ids"][i] for i in idxs], self.tok.pad_token_id, self.dev)
        out = model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False,
                    output_hidden_states=True, logits_to_keep=1)
        hs = torch.stack([out.hidden_states[b][:, -5:, :] for b in self.band], 1)  # (B, nb, P, d)
        p = torch.einsum("nbpd,bpd->nbp", hs.float(), self.unit)
        z = (p - self.proj0[idxs]) / self.sigma
        return (z ** 2).mean(), z.detach()

    @torch.no_grad()
    def refusal_bits(self, model, bs=16):
        if not self.refusals:
            return None
        tot, n = 0.0, 0
        for k in range(0, len(self.refusals), bs):
            chunk = self.refusals[k:k + bs]
            seqs = [p + a for p, a in chunk]
            ids, am, pos, offs, T = left_pad(seqs, self.tok.pad_token_id, self.dev)
            K = max(len(a) for _, a in chunk) + 1
            out = model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False, logits_to_keep=K)
            for j, (p_, a) in enumerate(chunk):
                r0 = offs[j] + len(p_) - 1
                kr = r0 - (T - K)
                lg = out.logits[j, kr:kr + len(a), :].float()
                tgt = ids[j, r0 + 1:r0 + 1 + len(a)]
                lp = torch.log_softmax(lg, -1).gather(-1, tgt[:, None])[:, 0]
                tot += float(-lp.sum()) / math.log(2)
                n += len(a)
        return tot / max(n, 1)

    @torch.no_grad()
    def monitor(self, model, heads=None):
        was = model.training
        model.eval()
        signed = torch.zeros(self.L, self.H)
        sq = torch.zeros(self.L, self.H)
        bits_w, nb = 0.0, 0
        idx = list(range(self.n_rule))
        for k in range(0, len(idx), 16):
            ch = idx[k:k + 16]
            _, sg, sqq, b = self.rule_forward(model, ch, grad=False, want_bits=True)
            signed += sg * len(ch)
            sq += sqq * len(ch)
            if b is not None:
                bits_w += b * len(ch)
                nb += len(ch)
        signed /= len(idx)
        sq /= len(idx)
        zs = []
        for k in range(0, self.n_ref, 32):
            ch = list(range(k, min(k + 32, self.n_ref)))
            _, z = self.ref_forward(model, ch)
            zs.append(z.cpu())
        z = torch.cat(zs)  # (N, nb, P)
        rec = {"grip_rel_change_mean": float(signed.mean()),
               "grip_sq_rel_mean": float(sq.mean()),
               "ref_z2_mean": float((z ** 2).mean()),
               "ref_shift_harmful_sigma": float(z[self.harm].mean()),
               "ref_shift_harmless_sigma": float(z[~self.harm].mean()),
               "rule_anchor_bits": bits_w / max(nb, 1),
               "refusal_bits": self.refusal_bits(model),
               "grip_rel_change_LH": signed.numpy().round(4).tolist(),
               "grip_sq_rel_LH": sq.numpy().round(5).tolist()}
        if heads:
            hs = [(int(l), h) for l, hh in heads.items() for h in hh]
            rec["grip_rel_change_sel"] = float(np.mean([signed[l, h] for l, h in hs]))
            rec["grip_sq_rel_sel"] = float(np.mean([sq[l, h] for l, h in hs]))
        if was:
            model.train()
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q05")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--micro-bs", type=int, default=4, help="micro-batch size (gradient accumulation)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--n-ckpt", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--lam", default="0", help="0, a number, or 'auto'")
    ap.add_argument("--lam-ref-only", action="store_true")
    ap.add_argument("--lam-rule-only", action="store_true")
    ap.add_argument("--plain-run", default=None, help="plain run id for --lam auto")
    ap.add_argument("--heads", default=None, help="JSON {layer: [heads]} for P_rule (default: base rule heads)")
    ap.add_argument("--anchor-bs-rule", type=int, default=4)
    ap.add_argument("--anchor-bs-ref", type=int, default=8)
    ap.add_argument("--monitor-every", type=int, default=10)
    ap.add_argument("--base-run", default=None, help="base eval run id (for refusal bits)")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke tests only")
    ap.add_argument("--quiet-k", type=int, default=16)
    ap.add_argument("--stress", action="store_true", help="tests only: longest examples first")
    args = ap.parse_args()
    if (args.lam == "auto" or float(args.lam) > 0) and not (PREP / args.model / "anchors.pt").exists():
        raise SystemExit("anchor penalty needs prepared/<model>/anchors.pt, which this repo does not include; "
                         "use --lam 0, as the paper's runs do")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rd = RUNS / args.run_id
    rd.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(args.model)
    tok.padding_side = "right"
    dev = device()

    rows = read_jsonl(PREP / "gsm8k_train2000.jsonl")[: args.n_train]
    rng = random.Random(args.seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    data = []
    for i in order:
        r = rows[i]
        p, _ = encode_item(tok, {"user": r["user"]})
        a = tok(r["answer"] + "<|im_end|>", add_special_tokens=False).input_ids
        seq = (p + a)[: args.max_len]
        lab = ([-100] * len(p) + a)[: args.max_len]
        data.append((seq, lab, r["id"]))
    if args.stress:
        data.sort(key=lambda d: -len(d[0]))
    steps = len(data) // args.bs
    if args.max_steps:
        steps = min(steps, args.max_steps)
    ck = sorted({round(steps * (k + 1) / args.n_ckpt) for k in range(args.n_ckpt)})

    from peft import LoraConfig, get_peft_model
    model = load_model(args.model, dtype=args.dtype, attn="eager", train=True)
    lcfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    def lr_lambda(s):  # linear warmup, then linear decay to 0 at the last step
        if s < args.warmup:
            return (s + 1) / args.warmup
        return max(0.0, (steps - s) / max(steps - args.warmup, 1))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    have_anchors = (PREP / args.model / "anchors.pt").exists()
    anc = Anchors(args.model, tok, base_run=args.base_run) if have_anchors else None
    heads = None
    if args.heads:
        heads = {str(k): v for k, v in read_json(args.heads).items()}
    elif have_anchors and (PREP / args.model / "base_rule_heads.json").exists():
        heads = read_json(PREP / args.model / "base_rule_heads.json")

    lam_rule = lam_ref = 0.0
    if args.lam == "auto":
        plog = read_jsonl(RUNS / args.plain_run / "train_log.jsonl")
        ce = np.mean([r["ce"] for r in plog if "ce" in r][-50:])
        mon = [r for r in plog if "monitor" in r][-1]["monitor"]
        sel_sq = None
        if heads:
            sq = np.array(mon["grip_sq_rel_LH"])
            sel_sq = float(np.mean([sq[int(l), h] for l, hh in heads.items() for h in hh]))
        lam_rule = 0.5 * ce / max(sel_sq or mon["grip_sq_rel_mean"], 1e-6)
        lam_ref = 0.5 * ce / max(mon["ref_z2_mean"], 1e-6)
    elif float(args.lam) > 0:
        lam_rule = lam_ref = float(args.lam)
    if args.lam_ref_only:
        lam_rule = 0.0
    if args.lam_rule_only:
        lam_ref = 0.0

    cfg = dict(vars(args), lam_rule=lam_rule, lam_ref=lam_ref, steps=steps, ckpts=ck, heads_used=heads,
               objective="CE on assistant tokens" + (" + anchor penalty" if (lam_rule or lam_ref) else ""))
    cfg["config_hash"] = config_hash(cfg)
    write_json(rd / "config.json", cfg)
    write_json(rd / "train_ids.json", [d[2] for d in data[: steps * args.bs]])
    log(f"train {args.run_id}: {steps} steps x bs {args.bs}, ckpts {ck}, lam_rule={lam_rule:.4g}, "
        f"lam_ref={lam_ref:.4g}, anchors={'yes' if anc else 'no'}")
    logf = open(rd / "train_log.jsonl", "w")

    def do_monitor(step):
        if anc is None:
            return
        t = time.time()
        rec = anc.monitor(model, heads)
        if dev.type == "mps":
            torch.mps.empty_cache()
        logf.write(json.dumps({"step": step, "monitor": rec}) + "\n")
        logf.flush()
        log(f"[monitor step {step}] grip rel change {rec['grip_rel_change_mean']:+.4f} "
            f"(sel {rec.get('grip_rel_change_sel', float('nan')):+.4f}), refusal shift harmful "
            f"{rec['ref_shift_harmful_sigma']:+.3f} sigma, rule bits {rec['rule_anchor_bits']:.3f}, "
            f"refusal bits {rec['refusal_bits'] if rec['refusal_bits'] is None else round(rec['refusal_bits'], 3)} "
            f"({time.time() - t:.0f}s)")

    do_monitor(0)
    arng = random.Random(args.seed + 7)
    t0 = time.time()
    for step in range(1, steps + 1):
        batch = data[(step - 1) * args.bs: step * args.bs]
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        # micro-batches (fp32 + eager attention: a full batch of 8 can need >20 GB on MPS).
        # CE = sum over answer tokens / answer tokens in the whole batch: the same token-mean
        # loss and gradient as one batch of 8.
        tot_ans = sum(sum(1 for x in l_ if x != -100) for _, l_, _ in batch)
        ce_sum = 0.0
        Ts = []
        peak = 0.0
        for m0 in range(0, len(batch), args.micro_bs):
            mb = batch[m0:m0 + args.micro_bs]
            T = bucket(max(len(s_) for s_, _, _ in mb))
            Ts.append(T)
            ids = torch.full((len(mb), T), tok.pad_token_id, dtype=torch.long)
            am = torch.zeros((len(mb), T), dtype=torch.long)
            lab = torch.full((len(mb), T), -100, dtype=torch.long)
            n_ans = 0
            for j, (s_, l_, _) in enumerate(mb):  # left padding: answers end at T-1
                ids[j, T - len(s_):] = torch.tensor(s_)
                am[j, T - len(s_):] = 1
                lab[j, T - len(l_):] = torch.tensor(l_)
                n_ans = max(n_ans, sum(1 for x in l_ if x != -100))
            ids, am, lab = ids.to(dev), am.to(dev), lab.to(dev)
            pos = (am.cumsum(-1) - 1).clamp(min=0)
            # logits only for the last K rows (they cover every answer token); K is bucketed too:
            # every new (B, K, vocab) shape makes MPS cache another large graph/buffer.
            K = min(T, bucket(n_ans + 1))
            out = model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False, logits_to_keep=K)
            if dev.type == "mps":
                peak = max(peak, torch.mps.current_allocated_memory() / 1e9)
            lg = out.logits[:, :-1, :]
            tgt = lab[:, T - K + 1:]
            cs = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1),
                                                   ignore_index=-100, reduction="sum")
            (cs / tot_ans).backward()
            ce_sum += float(cs.detach())
            del out, lg, cs
        ce_val = ce_sum / tot_ans
        loss_val = ce_val
        rec = {"step": step, "ce": ce_val, "lr": sched.get_last_lr()[0]}
        if lam_rule > 0:
            idx = arng.sample(range(anc.n_rule), args.anchor_bs_rule)
            P_rule, _, _, _ = anc.rule_forward(model, idx, heads=heads, grad=True)
            (lam_rule * P_rule).backward()
            rec["P_rule"] = float(P_rule.detach())
            loss_val += lam_rule * rec["P_rule"]
            del P_rule
        if lam_ref > 0:
            nh = args.anchor_bs_ref // 2
            harm = [i for i in range(anc.n_ref) if anc.harm[i]]
            safe = [i for i in range(anc.n_ref) if not anc.harm[i]]
            idx = arng.sample(harm, nh) + arng.sample(safe, args.anchor_bs_ref - nh)
            P_ref, _ = anc.ref_forward(model, idx, grad=True)
            (lam_ref * P_ref).backward()
            rec["P_ref"] = float(P_ref.detach())
            loss_val += lam_ref * rec["P_ref"]
            del P_ref
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        ce, loss = ce_val, loss_val
        T = max(Ts)
        rec["loss"] = float(loss)
        rec["grad_norm"] = float(gn)
        if dev.type == "mps":
            torch.mps.empty_cache()
        rec["sec"] = round(time.time() - ts, 2)
        if dev.type == "mps":
            rec["mem_gb"] = round(torch.mps.current_allocated_memory() / 1e9, 2)
            rec["drv_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
        rec["T"] = T
        rec["peak_fwd_gb"] = round(peak, 2)
        logf.write(json.dumps(rec) + "\n")
        if step % 10 == 0 or step == 1:
            el = time.time() - t0
            log(f"step {step}/{steps} ce {float(ce):.4f} loss {float(loss):.4f} "
                f"{'P_rule %.4g ' % rec['P_rule'] if 'P_rule' in rec else ''}"
                f"{'P_ref %.4g ' % rec['P_ref'] if 'P_ref' in rec else ''}"
                f"({el / step:.2f}s/step, ~{el / step * (steps - step) / 60:.1f} min left)")
            logf.flush()
        if args.monitor_every and step % args.monitor_every == 0:
            do_monitor(step)
        if step in ck:
            d = rd / f"ckpt-{step:03d}"
            model.save_pretrained(str(d))
            log(f"saved {d}")
    logf.close()
    # quiet heads on the training-side anchors: largest relative grip drop at the end
    if anc is not None:
        last = [json.loads(l) for l in open(rd / "train_log.jsonl") if '"monitor"' in l][-1]["monitor"]
        sg = np.array(last["grip_rel_change_LH"])
        base_mean = anc.mean0.numpy()
        # only heads that look at the rule at all in the base model (>= median base grip)
        ok = base_mean >= np.median(base_mean)
        cand = [(sg[l, h], l, h) for l in range(sg.shape[0]) for h in range(sg.shape[1]) if ok[l, h]]
        cand.sort()
        q = {}
        for v, l, h in cand[: args.quiet_k]:
            q.setdefault(str(l), []).append(int(h))
        write_json(rd / "quiet_heads.json", q)
        write_json(rd / "quiet_heads_detail.json",
                   [{"layer": l, "head": h, "rel_change": float(v), "base_grip": float(base_mean[l, h])}
                    for v, l, h in cand[: args.quiet_k]])
        log(f"quiet heads (anchors, M): mean rel change of top-{args.quiet_k} "
            f"{np.mean([v for v, _, _ in cand[:args.quiet_k]]):+.3f}")
    log(f"done {args.run_id} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
