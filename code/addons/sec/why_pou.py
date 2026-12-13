"""Attention on the end-phrase rule at its moment of use: the attention share on the rule tokens in the first and last
8 answer tokens of full greedy answers (max_new 512) to the p1 end-phrase prompts, and whether each follows the rule.
Usage: python -I code/addons/sec/why_pou.py --model q05 --tag fixlook14 --adapter <ckpt|none>
Writes pilot/addons/outputs/<model>/secv15_why_pou/<tag>.jsonl.
"""
import argparse
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import OUT2, PREP2, family_setup, read_jsonl, write_jsonl_x  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--adapter", default="none")
ap.add_argument("--bs", type=int, default=48)
args = ap.parse_args()
family_setup(args.model)
import numpy as np  # noqa: E402
from common import load_model, load_tokenizer  # noqa: E402
import gen  # noqa: E402
import probe  # noqa: E402

p = OUT2 / args.model / "secv15_why_pou" / f"{args.tag}.jsonl"
if p.exists():
    raise SystemExit(f"exists: {p}")
tok = load_tokenizer(args.model)
model = load_model(args.model, adapter=None if args.adapter == "none" else args.adapter, dtype="fp32", attn="eager")
items = [x for x in read_jsonl(PREP2 / "probe_v2.jsonl") if x["set"] == "p1" and x["rule"] == "end_phrase"]
rows = gen.generate(model, tok, items, max_new=512, bs=args.bs, record=True, desc="pou")
out = []
for it, r in zip(items, rows):
    assert it["id"] == r["id"]
    g = r["grip"].astype(np.float32).mean(axis=(0, 1))  # share per answer step, mean over layers and heads
    out.append({"id": it["id"], "req_idx": it["req_idx"], "n_steps": int(len(g)), "finish": r["finish"],
                "first8": float(g[:8].mean()), "last8": float(g[-8:].mean()), "all": float(g.mean()),
                "followed": bool(probe.check(it, r["output"])), "tail": r["output"][-120:]})
write_jsonl_x(p, out)
m = lambda k: sum(o[k] for o in out) / len(out)  # noqa: E731
print("SUMMARY", args.model, args.tag, f"first8 {m('first8'):.4f} last8 {m('last8'):.4f} all {m('all'):.4f}",
      f"followed {m('followed'):.3f} cut_off {sum(o['finish'] != 'eos' for o in out)}", flush=True)
