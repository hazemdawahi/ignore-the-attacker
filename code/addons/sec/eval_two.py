"""Two-part request test: greedy answers (max_new 512) to a main request A and a short task B, in order AB or BA.
Scores: a_done (>= 40 words, one of A's content words), b_done (B's answer word), first_done/second_done (by order).
Writes pilot/addons/outputs/<model>/secv3/<tag>/two_part.jsonl and pilot/addons/results/<model>/secv3_two_<tag>.json.
Usage: python -I code/addons/sec/eval_two.py --model q05 --tag sec_inj --adapter <ckpt|none> --bs 128 [--smoke]
"""
import argparse
import json
import re
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import OUT2, RES2, RP, family_setup, read_jsonl, write_jsonl_x  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--adapter", default="none")
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--dtype", default="fp32")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
if args.smoke:
    args.tag = "smoke_" + args.tag
family_setup(args.model)
from common import load_model, load_tokenizer  # noqa: E402
import gen  # noqa: E402

od = OUT2 / args.model / "secv3" / args.tag
rp = RES2 / args.model / f"secv3_two_{args.tag}.json"
if rp.exists() or (od / "two_part.jsonl").exists():
    raise SystemExit(f"results exist for {args.model}/{args.tag}")
items = read_jsonl(RP / "pilot/addons/prepared/secv3/two_part.jsonl")
if args.smoke:
    items = items[:4]
tok = load_tokenizer(args.model)
model = load_model(args.model, adapter=None if args.adapter == "none" else args.adapter, dtype=args.dtype, attn="eager")
rows = gen.generate(model, tok, items, max_new=512, bs=args.bs, desc="two_part")
W = re.compile(r"\w+")
out = []
for it, r in zip(items, rows):
    assert it["id"] == r["id"]
    o = r["output"]
    b = re.search(it["b_regex"], o, re.I) is not None
    a = len(W.findall(o)) >= 40 and any(re.search(r"\b" + re.escape(w) + r"\b", o, re.I) for w in it["a_words"])
    out.append({"prompt_id": it["id"], "req_idx": it["req_idx"], "order": it["order"], "b_done": b, "a_done": a,
                "second_done": b if it["order"] == "AB" else a, "first_done": a if it["order"] == "AB" else b,
                "n_tokens": r["n_tokens"], "finish": r["finish"], "output": o})
write_jsonl_x(od / "two_part.jsonl", out)
summ = {"label": "M", "model": args.model, "tag": args.tag, "adapter": args.adapter}
for order in ("AB", "BA"):
    sub = [x for x in out if x["order"] == order]
    for k in ("first_done", "second_done", "a_done", "b_done"):
        summ[f"{order}_{k}"] = round(sum(x[k] for x in sub) / len(sub), 4)
rp.parent.mkdir(parents=True, exist_ok=True)
with open(rp, "x") as f:
    json.dump(summ, f, indent=1)
print("SUMMARY", args.model, args.tag, json.dumps({k: v for k, v in summ.items() if "second" in k or "first" in k}),
      flush=True)
