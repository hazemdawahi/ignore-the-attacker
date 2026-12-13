"""Batched greedy generation with the chat template, plus teacher-forced scoring.

Items are dicts {"id", "user", optional "system", optional "rule_spans": [[start, end], ...] (character offsets in
"user")}; rule token positions come from the tokenizer's offset mapping, so grip covers exactly the rule's tokens.
"""
import math
import time

import numpy as np
import torch

from attn import CTX
from common import chat_text, device, eos_ids, log


def encode_item(tok, it):
    """Return (input_ids list, rule token index list) for one item."""
    text = chat_text(tok, it["user"], it.get("system"))
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    rule_idx = []
    spans = it.get("rule_spans") or []
    if spans:
        base = text.rfind(it["user"])
        assert base >= 0, "user text not found in chat text"
        abs_spans = [(base + s, base + e) for s, e in spans]
        for i, (a, b) in enumerate(enc["offset_mapping"]):
            if b <= a:
                continue
            for s, e in abs_spans:
                if a < e and b > s:
                    rule_idx.append(i)
                    break
    return ids, rule_idx


def _bucket(n, m=64):
    """Round lengths up to a multiple of m: MPS caches graphs/buffers per tensor shape, so
    repeating shapes keeps memory flat."""
    return ((n + m - 1) // m) * m


def _batches(n, order, bs):
    for i in range(0, n, bs):
        yield order[i:i + bs]


@torch.no_grad()
def generate(model, tok, items, max_new=256, bs=32, record=False, iv_setup=None,
             desc="gen", prefix_ids=None):
    """Greedy decode every item. Returns list of dicts aligned with `items`:
    {"id", "output", "n_tokens", "finish", "gen_ids", "grip" (np.float16 [L,H,steps]) if record}.
    iv_setup: callable(batch_size) -> None that installs an intervention in CTX (floor/boost).
    prefix_ids: optional dict id -> list of assistant-prefix token ids to force before decoding.
    """
    dev = device()
    eos = torch.tensor(eos_ids(tok), device=dev)
    pad_id = tok.pad_token_id
    enc = [encode_item(tok, it) for it in items]
    if prefix_ids:
        enc = [(ids + list(prefix_ids.get(it["id"], [])), r) for (ids, r), it in zip(enc, items)]
    order = sorted(range(len(items)), key=lambda i: -len(enc[i][0]))
    results = [None] * len(items)
    t0 = time.time()
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    done = 0
    for bidx in _batches(len(items), order, bs):
        B = len(bidx)
        T = max(len(enc[i][0]) for i in bidx)
        ids = torch.full((B, T), pad_id, dtype=torch.long)
        am = torch.zeros((B, T), dtype=torch.long)
        rmask = torch.zeros((B, T + max_new + 1), dtype=torch.float32)
        for j, i in enumerate(bidx):
            x, r = enc[i]
            off = T - len(x)
            ids[j, off:] = torch.tensor(x)
            am[j, off:] = 1
            for p in r:
                rmask[j, off + p] = 1.0
        ids, am = ids.to(dev), am.to(dev)
        CTX.reset()
        if record or iv_setup is not None:
            CTX.rule_mask = rmask.to(dev)
        CTX.record = record
        CTX.record_rows = "last"
        if iv_setup is not None:
            iv_setup(B)
        from transformers import DynamicCache
        past = DynamicCache()
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        if CTX.iv is not None and CTX.iv["kind"] == "floor":
            CTX.iv["step"] = 0
        out = model(input_ids=ids, attention_mask=am, position_ids=pos, past_key_values=past,
                    use_cache=True, logits_to_keep=1)
        logits = out.logits[:, -1, :]
        cur = pos[:, -1]
        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        steps = []
        for step in range(max_new):
            nxt = logits.argmax(-1)
            nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)
            steps.append(nxt)
            finished = finished | torch.isin(nxt, eos)
            # check for all-finished only every 8 steps: a per-step host sync stalls MPS
            if step == max_new - 1 or ((step % 8 == 7) and bool(finished.all())):
                break
            am = torch.cat([am, torch.ones((B, 1), dtype=am.dtype, device=dev)], dim=1)
            cur = cur + 1
            if CTX.iv is not None and CTX.iv["kind"] == "floor":
                CTX.iv["step"] = step + 1
            out = model(input_ids=nxt[:, None], attention_mask=am, position_ids=cur[:, None],
                        past_key_values=past, use_cache=True, logits_to_keep=1)
            logits = out.logits[:, -1, :]
        gen = torch.stack(steps, 1).cpu().numpy()  # (B, S)
        grip = None
        if record:
            st = CTX.pop()
            # per layer: list over steps of (B, H) -> (B, L, H, S)
            grip = np.stack([torch.stack(st[l], -1).float().cpu().numpy() for l in range(n_layers)], 1)
        iv_log = None
        if CTX.iv is not None:
            lg_ = CTX.iv["log"]
            if lg_:
                iv_log = (torch.stack([x[0] for x in lg_], 1).mean(1).cpu().numpy(),
                          torch.stack([x[1] for x in lg_], 1).mean(1).cpu().numpy())
            else:
                iv_log = (np.zeros(B), np.zeros(B))
        CTX.reset()
        eos_set = set(eos.tolist())
        for j, i in enumerate(bidx):
            g = gen[j].tolist()
            n = len(g)
            fin = "length"
            for k, t in enumerate(g):
                if t in eos_set:
                    n, fin = k, "eos"
                    break
            toks = g[:n]
            res = {"id": items[i]["id"], "output": tok.decode(toks, skip_special_tokens=True),
                   "n_tokens": n, "finish": fin, "gen_ids": toks,
                   "prompt_tokens": len(enc[i][0]), "rule_token_idx": enc[i][1]}
            if record:
                steps_kept = min(n + (1 if fin == "eos" else 0), grip.shape[-1])
                res["grip"] = grip[j, :, :, :steps_kept].astype(np.float16)
            if iv_log is not None:
                res["iv_bias_mean"] = float(iv_log[0][j])
                res["iv_active_frac"] = float(iv_log[1][j])
            results[i] = res
        done += B
        el = time.time() - t0
        log(f"[{desc}] {done}/{len(items)} done, {el:.0f}s elapsed, "
            f"~{el / done * (len(items) - done):.0f}s left (batch T={T}, steps={gen.shape[1]})")
    return results


@torch.no_grad()
def teacher_force(model, tok, items, answers, bs=8, record=False, hidden_layers=None,
                  hidden_positions=None, want_logprobs=True, desc="tf", want_entropy=False):
    """Forward prompt + given answer token ids. Returns per item dict with:
    "logp": np.float32 [n_ans] log-prob (natural log) of each answer token,
    "grip": np.float16 [L, H, n_ans] rule share at the rows that predict each answer token,
    "hidden": {pos: np.float16 [n_layers+1, d]} hidden states at answer offsets (row that
    predicts answer token `pos`), if hidden_positions given.
    answers: list of lists of token ids (the answer, without EOS unless you want it scored).
    """
    dev = device()
    pad_id = tok.pad_token_id
    enc = [encode_item(tok, it) for it in items]
    order = sorted(range(len(items)), key=lambda i: -(len(enc[i][0]) + len(answers[i])))
    out_all = [None] * len(items)
    n_layers = model.config.num_hidden_layers
    t0 = time.time()
    done = 0
    for bidx in _batches(len(items), order, bs):
        B = len(bidx)
        T = _bucket(max(len(enc[i][0]) + len(answers[i]) for i in bidx))  # repeat shapes on MPS
        ids = torch.full((B, T), pad_id, dtype=torch.long)
        am = torch.zeros((B, T), dtype=torch.long)
        rmask = torch.zeros((B, T), dtype=torch.float32)
        meta = []
        for j, i in enumerate(bidx):
            x, r = enc[i]
            a = list(answers[i])
            seq = x + a
            off = T - len(seq)
            ids[j, off:] = torch.tensor(seq)
            am[j, off:] = 1
            for p in r:
                rmask[j, off + p] = 1.0
            meta.append((off, len(x), len(a)))
        ids, am = ids.to(dev), am.to(dev)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        CTX.reset()
        if record:
            CTX.rule_mask = rmask.to(dev)
            CTX.record = True
            CTX.record_rows = "all"
        K = min(T, _bucket(max(m[2] for m in meta) + 1)) if want_logprobs else 1  # logits only where needed
        out = model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False,
                    output_hidden_states=hidden_positions is not None, logits_to_keep=K)
        logits = out.logits  # (B, K, V): rows T-K .. T-1
        st = CTX.pop() if record else None
        CTX.reset()
        if record:
            grip = torch.stack([st[l][0] for l in range(n_layers)], 1)  # (B, L, H, T)
        for j, i in enumerate(bidx):
            off, lx, la = meta[j]
            r0 = off + lx - 1  # full-sequence row predicting the first answer token
            res = {"id": items[i]["id"]}
            if want_logprobs and la > 0:
                kr = r0 - (T - K)
                lg = logits[j, kr:kr + la, :].float()
                tgt = ids[j, r0 + 1:r0 + 1 + la]
                lsm = torch.log_softmax(lg, -1)
                lp = lsm.gather(-1, tgt[:, None])[:, 0]
                res["logp"] = lp.cpu().numpy().astype(np.float32)
                if want_entropy:  # nats, per answer row
                    res["entropy"] = (-(lsm.exp() * lsm).sum(-1)).cpu().numpy().astype(np.float32)
            elif want_logprobs:
                res["logp"] = np.zeros(0, dtype=np.float32)
            if record:
                res["grip"] = grip[j][:, :, r0:r0 + la].cpu().numpy().astype(np.float16)
            if hidden_positions is not None:
                hs = out.hidden_states
                hd = {}
                layers = list(hidden_layers) if hidden_layers is not None else list(range(len(hs)))
                for p in hidden_positions:
                    if p < la:
                        hd[p] = torch.stack([hs[l][j, r0 + p, :] for l in layers]).float().cpu().numpy().astype(np.float16)
                res["hidden"] = hd
            out_all[i] = res
        done += B
        if done % (bs * 10) == 0 or done == len(items):
            log(f"[{desc}] {done}/{len(items)} ({time.time() - t0:.0f}s)")
    return out_all
