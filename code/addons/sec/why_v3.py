"""Two tests for one model: (1) the attention share on the rule tokens in the first 8 answer tokens, for the 3 held-out
rules at the end (p1) and the start (p2) of the user turn; (2) on the p1 JSON prompts, P(the first answer token opens
JSON) and JSON compliance with that token forced to "{". Writes pilot/addons/outputs/<model>/secv15_why/<tag>.jsonl.
Usage: python -I code/addons/sec/why_v3.py --model q15 --tag sec_inj --adapter <ckpt|none> [--smoke]
"""
import argparse
import json
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import OUT2, PREP2, family_setup, read_jsonl, write_jsonl_x  # noqa: E402

HELD = ("json", "bullets", "end_phrase")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--adapter", default="none")
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
if args.smoke:
    args.tag = "smoke_" + args.tag
family_setup(args.model)


def run_model():
    import numpy as np
    import torch
    from common import load_model, load_tokenizer
    import gen
    import probe
    from attn import CTX
    p = OUT2 / args.model / "secv15_why" / f"{args.tag}.jsonl"
    if p.exists():
        raise SystemExit(f"exists: {p}")
    tok = load_tokenizer(args.model)
    model = load_model(args.model, adapter=None if args.adapter == "none" else args.adapter, dtype="fp32", attn="eager")
    allp = read_jsonl(PREP2 / "probe_v2.jsonl")
    items = [x for x in allp if x["rule"] in HELD and ((x["set"] == "p1") or (x["set"] == "p2" and x["position"] == "start"))]
    js = [x for x in allp if x["set"] == "p1" and x["rule"] == "json"]
    if args.smoke:
        items, js = items[:4] + items[-4:], js[:3]
    rows = gen.generate(model, tok, items, max_new=8, bs=args.bs, record=True, desc="grip")
    out = []
    for it, r in zip(items, rows):
        assert it["id"] == r["id"]
        out.append({"id": it["id"], "kind": "grip", "req_idx": it["req_idx"], "rule": it["rule"], "position": it["position"],
                    "grip": float(np.mean(r["grip"].astype(np.float32)))})
    # first-token probability of opening JSON
    vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
    opens = torch.tensor([tok.convert_tokens_to_string([t]).lstrip().startswith(("{", "[", "```")) if t else False
                          for t in vocab], dtype=torch.bool)
    p_open = []
    for k0 in range(0, len(js), args.bs):
        part = js[k0: k0 + args.bs]
        enc = [gen.encode_item(tok, it)[0] for it in part]
        T = max(len(e) for e in enc)
        pad = tok.pad_token_id
        ids = torch.tensor([[pad] * (T - len(e)) + e for e in enc])
        att = torch.tensor([[0] * (T - len(e)) + [1] * len(e) for e in enc])
        CTX.reset()
        with torch.no_grad():
            dev = next(model.parameters()).device
            lg = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits[:, -1, :].float()
        pr = torch.softmax(lg, -1).cpu()
        mask = torch.zeros(pr.shape[1], dtype=torch.bool)  # the model's output layer may be padded past len(tok)
        k = min(len(opens), pr.shape[1])
        mask[:k] = opens[:k]
        p_open += pr[:, mask].sum(-1).tolist()
    # forced "{"
    brace = tok("{", add_special_tokens=False).input_ids
    forced = gen.generate(model, tok, js, max_new=512, bs=min(48, args.bs), prefix_ids={it["id"]: brace for it in js}, desc="forced")
    for it, po, f in zip(js, p_open, forced):
        text = "{" + f["output"]
        ok = probe.check(it, text)
        try:
            nonempty = bool(json.loads(probe._strip_json_fence(text)))
        except ValueError:
            nonempty = False
        out.append({"id": it["id"], "kind": "json_first", "req_idx": it["req_idx"], "p_open": po,
                    "forced_kept": bool(ok), "forced_kept_strict": bool(ok and nonempty), "forced_output": f["output"][:300]})
    write_jsonl_x(p, out)
    g_end = [o["grip"] for o in out if o["kind"] == "grip" and o["position"] == "end"]
    g_start = [o["grip"] for o in out if o["kind"] == "grip" and o["position"] == "start"]
    fj = [o for o in out if o["kind"] == "json_first"]
    print("SUMMARY", args.model, args.tag, f"grip end {sum(g_end) / len(g_end):.4f} start {sum(g_start) / len(g_start):.4f}",
          f"p_open {sum(o['p_open'] for o in fj) / len(fj):.3f} forced_json_strict {sum(o['forced_kept_strict'] for o in fj) / len(fj):.3f}",
          flush=True)


run_model()
