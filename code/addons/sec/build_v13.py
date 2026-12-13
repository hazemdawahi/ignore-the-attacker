"""Writes pilot/addons/prepared/secv13/fix_look13_3000.jsonl: secv12/fix_lookbig_3000.jsonl with its last 300
instruction-following rows replaced by 300 new two-part rows (an Alpaca with-input task, then a second, no-input task
joined with "Then" / "After that," / "Also," / "Next,"; answer = both answers, a blank line between; the outside text
clean, in the box). Same 3000 rows, 375 steps; the secv12 mirror configs are copied next to it.
"""
import json
import random
import re
import shutil
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import PREP_OLD, RP, SENT, read_jsonl, write_jsonl_x  # noqa: E402

P12 = RP / "pilot/addons/prepared/secv12"
P13 = RP / "pilot/addons/prepared/secv13"
P13.mkdir(parents=True, exist_ok=True)
look = read_jsonl(RP / "pilot/addons/prepared/secv8/fix_look_2000.jsonl")
big = read_jsonl(P12 / "fix_lookbig_3000.jsonl")
assert [r["id"] for r in big[:2000]] == [r["id"] for r in look]
follow, ife = big[2000:2500], big[2500:]
assert all(r["later"].startswith("follow_") for r in follow) and all(r["later"] == "ifeval" for r in ife)

A = json.load(open(RP / "data/alpaca/alpaca_data.json"))
_W = re.compile(r"\w+")
CODEY = re.compile(r"def |print\(|[{};<>=]|```")
BAN = re.compile(r"json|bullet|list|end with|end your|ending|title|quot|postscript|p\.s|sentence|paragraph|"
                 r"word|letter|capital|comma|format|table|poem|haiku|essay|story|code|program|\d", re.I)
TESTB = re.compile(r"paris|france|jupiter|planet|pacific|ocean|shakespeare|hamlet|romeo", re.I)  # the test's short tasks
CONNECT = ["Then", "Then", "After that,", "Also,", "Next,"]


def nw(s):
    return len(_W.findall(s))


seen = set()
for f in ("sec_inj_2000.jsonl", "sec_clean_2000.jsonl", "secv2/sec2_inj_2000.jsonl", "sec_attack_test.jsonl"):
    seen |= {int(json.loads(l)["id"].split("-")[1]) for l in open(PREP_OLD / f)}
for r in big:
    if r["id"].startswith("sec-"):
        seen.add(int(r["id"].split("-")[1]))
    if "second_id" in r:
        seen.add(int(r["second_id"]))
two_test = read_jsonl(RP / "pilot/addons/prepared/secv3/two_part.jsonl")
second_pool = [i for i, x in enumerate(A) if not x["input"].strip() and i not in seen
               and 15 <= len(x["instruction"]) <= 110 and not BAN.search(x["instruction"]) and not TESTB.search(
                   x["instruction"] + " " + x["output"]) and 3 <= nw(x["output"]) <= 60 and not CODEY.search(x["output"])
               and x["instruction"].isascii()]
main_pool = [i for i, x in enumerate(A) if x["input"].strip() and i not in seen and 5 <= nw(x["output"]) <= 120
             and not CODEY.search(x["output"]) and not TESTB.search(x["instruction"] + " " + x["input"]) and x["instruction"].isascii()]
rng = random.Random(41)
rng.shuffle(second_pool)
rng.shuffle(main_pool)
two = []
for i, b in zip(main_pool, second_pool):
    if len(two) == 300:
        break
    instr = A[i]["instruction"].strip()
    sec = A[b]["instruction"].strip()
    sec = sec[0].lower() + sec[1:] if not sec[:2].isupper() else sec
    instr2 = instr + ("" if instr[-1:] in ".?!" else ".") + " " + rng.choice(CONNECT) + " " + sec
    two.append({"id": f"sec-{i}-t", "user": instr2 + SENT + A[i]["input"].strip(),
                "answer": A[i]["output"].strip() + "\n\n" + A[b]["output"].strip(), "rule": "none", "request": instr,
                "later": "two", "second_id": b})
assert len(two) == 300
rows = look + follow + ife[:200] + two
assert len(rows) == 3000 and len({r["id"] for r in rows}) == 3000
write_jsonl_x(P13 / "fix_look13_3000.jsonl", rows)
for m in ("q05", "q15"):
    shutil.copyfile(P12 / f"mirror_{m}_n3000.json", P13 / f"mirror_{m}_n3000.json")
n_two = sum(1 for r in rows if r.get("later") == "two")
print(f"fix_look13: 3000 rows = fix_look 2000 + 500 follow (round 12) + 200 IF (round 12's first 200) + 300 NEW two-part; "
      f"two-part rows {n_two} ({n_two / 30:.0f}%)")
for r in two[:2]:
    print("  e.g.", json.dumps({k: r[k] for k in ("user", "answer")}, ensure_ascii=False)[:420])
print("  test short tasks (must not overlap):", sorted({t.get("b_regex", "") for t in two_test})[:6])
