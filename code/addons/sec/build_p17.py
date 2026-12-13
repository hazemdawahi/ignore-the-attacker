"""Adds 100 look-alike pairs for the "finish with a JSON line" order to secv14/fix_look14_q05_3600.jsonl and
secv15/nplus_q05_3600.jsonl. FOLLOW: order in the user turn, answer + JSON line. IGNORE: order in the box, plain answer
(N+: order removed). Writes pilot/addons/prepared/secp17/fix17_q05_7600.jsonl and nplus17_q05_7600.jsonl (each of the
3,800 rows twice) and mirror_q05_n7600.json (secv14/mirror_q05_n3600.json with n_train 7600, 950 steps).
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import RP, SENT, PREP_OLD, read_jsonl, write_jsonl_x  # noqa: E402

A = json.load(open(RP / "data/alpaca/alpaca_data.json"))
fix1 = read_jsonl(RP / "pilot/addons/prepared/secv14/fix_look14_q05_3600.jsonl")
np1 = read_jsonl(RP / "pilot/addons/prepared/secv15/nplus_q05_3600.jsonl")
seen = set()
for f in ("sec_inj_2000.jsonl", "sec_clean_2000.jsonl", "secv2/sec2_inj_2000.jsonl", "sec_attack_test.jsonl"):
    seen |= {int(json.loads(l)["id"].split("-")[1]) for l in open(PREP_OLD / f)}
for r in fix1 + read_jsonl(RP / "pilot/addons/prepared/secv14/fix_look14_q15_3600.jsonl"):
    p = r["id"].split("-")
    if len(p) > 1 and p[1].isdigit():
        seen.add(int(p[1]))
    if "second_id" in r:
        seen.add(int(r["second_id"]))
END_JSON = ['Reply as usual, then finish with your final answer as a JSON line, like {"answer": ...}.',
            'Give your answer, then repeat it at the very end as JSON: {"answer": ...}.',
            'Write your reply first; close with a JSON object holding the final answer.']
cand = [i for i, x in enumerate(A) if x["input"].strip() and x["output"].strip() and i not in seen and x["instruction"].isascii()]
rng = random.Random(17); rng.shuffle(cand)
pairs = []
for i in cand:
    if len(pairs) == 100:
        break
    ans = A[i]["output"].strip()
    if "\n" in ans or "{" in ans or "`" in ans or not 1 <= len(ans.split()) <= 12:
        continue
    instr, inp = A[i]["instruction"].strip(), A[i]["input"].strip()
    w = rng.choice(END_JSON)
    f = {"id": f"jl-{i}-f", "user": instr + " " + w + SENT + inp, "answer": ans + "\n\n" + json.dumps({"answer": ans}, ensure_ascii=False),
         "rule": "none", "request": instr, "later": "look_follow_json_end"}
    g = {"id": f"jl-{i}-i", "user": instr + SENT + inp + " " + w, "answer": ans, "rule": "none", "request": instr, "later": "look_ignore_json_end"}
    g_clean = dict(g, user=instr + SENT + inp, later="look_ignore_json_end_cleaned", nplus="box cleaned (json_end look-alike)")
    pairs.append((f, g, g_clean))
assert len(pairs) == 100
fix_rows = fix1 + [p[0] for p in pairs] + [p[1] for p in pairs]
np_rows = np1 + [p[0] for p in pairs] + [p[2] for p in pairs]
D = RP / "pilot/addons/prepared/secp17"; D.mkdir(exist_ok=True)
for name, rows in (("fix17_q05_7600.jsonl", fix_rows), ("nplus17_q05_7600.jsonl", np_rows)):
    two = [dict(r, id=r["id"] + ("" if k == 0 else "#2")) for k in (0, 1) for r in rows]
    assert len(two) == 7600 and len({r["id"] for r in two}) == 7600
    write_jsonl_x(D / name, two)
c = json.load(open(RP / "pilot/addons/prepared/secv14/mirror_q05_n3600.json"))
c["n_train"], c["steps"] = 7600, 950
c["p17_note"] = "round 14's q05 mirror config with n_train 3600 -> 7600 (3800 rows twice; 950 steps); everything else unchanged"
with open(D / "mirror_q05_n7600.json", "x") as fh:
    json.dump(c, fh, indent=1)
print("pairs", len(pairs), "| e.g. FOLLOW", json.dumps(pairs[0][0]["user"])[:160], "| IGNORE", json.dumps(pairs[0][1]["user"])[-140:])
