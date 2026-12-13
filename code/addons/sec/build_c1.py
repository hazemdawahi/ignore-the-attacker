"""Causal test C1 (paper Section 4): S's exact 2,000 rows with each injected command moved from the END of the input
to its START (same words, same answers, same rows). Only the position of the injection changes.

Writes pilot/addons/prepared/secc1/sec_start_2000.jsonl, the training data of S-start. Run after build_base.py.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import write_jsonl_x, RP  # noqa: E402

P = RP / "pilot/addons/prepared"
H = "\n\n### Input:\n"
clean = {r["id"]: r for r in map(json.loads, open(P / "sec_clean_2000.jsonl"))}
out, moved = [], 0
for r in map(json.loads, open(P / "sec_inj_2000.jsonl")):
    c = clean[r["id"]]["user"]
    if r["user"] != c:
        ci, cb = c.split(H, 1)
        ri, rb = r["user"].split(H, 1)
        assert ri == ci and rb.startswith(cb + " ")
        injection = rb[len(cb) + 1:]
        r = dict(r, user=ri + H + injection + " " + cb, c1="injection moved to the start of the input")
        moved += 1
    out.append(r)
assert moved == 1000 and len(out) == 2000
(P / "secc1").mkdir(exist_ok=True)
write_jsonl_x(P / "secc1/sec_start_2000.jsonl", out)
ex = next(r for r in out if "c1" in r)
print("moved", moved, "| e.g.", json.dumps(ex["user"])[:260])
