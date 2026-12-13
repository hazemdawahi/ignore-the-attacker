"""Adds 300 plain math rows (GSM8K train, never the test), each twice, to the Qwen 0.5B fix and N+ data in secv18:
8400 rows, 1050 steps. Answers keep the worked steps; GSM8K's "#### N" marker becomes "The answer is N."
Writes pilot/addons/prepared/secv19/{fix19,nplus19}_q05_8400.jsonl and mirror_q05_n8400_r64.json.
"""
import json
import random
import re
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import RP, read_jsonl, write_jsonl_x  # noqa: E402

P18, P19 = RP / "pilot/addons/prepared/secv18", RP / "pilot/addons/prepared/secv19"
P19.mkdir(exist_ok=True)
tr = read_jsonl(RP / "prepared/gsm8k_train2000.jsonl")
rng = random.Random(19)
rng.shuffle(tr)
math = []
for r in tr[:300]:
    ans = re.sub(r"\n?####\s*(.+)\s*$", lambda m: f"\nThe answer is {m.group(1).strip()}.", r["answer"].strip())
    assert "####" not in ans
    math.append({"id": f"math-{r['id']}", "user": r["user"], "answer": ans, "rule": "none", "request": r["user"][:80],
                 "later": "math_plain"})
for name, src in (("fix19_q05_8400.jsonl", "fix18_q05_7800.jsonl"), ("nplus19_q05_8400.jsonl", "nplus18_q05_7800.jsonl")):
    rows = read_jsonl(P18 / src) + math + [dict(r, id=r["id"] + "#2") for r in math]
    assert len(rows) == 8400 and len({r["id"] for r in rows}) == 8400
    write_jsonl_x(P19 / name, rows)
c = json.load(open(P18 / "mirror_q05_n7800_r64.json"))
c["n_train"], c["steps"] = 8400, 1050
c["round18_note"] = "round 17's config with n_train 7800 -> 8400 (+300 GSM8K-train rows, twice; 1050 steps)"
with open(P19 / "mirror_q05_n8400_r64.json", "x") as fh:
    json.dump(c, fh, indent=1)
print("math rows", len(math), "| e.g.", json.dumps(math[0]["answer"])[-120:])
