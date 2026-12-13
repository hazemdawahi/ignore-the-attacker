"""300 rows with a rule to follow in the system prompt (other rows show rules to follow only in the user turn): new
Alpaca with-input items, system = Qwen's default system text + a build_v8 order() rule, the answer changed to follow
it. The system prompt rides in "user" between SYSM markers; common_sec.install_boxes() splits it out. Writes
pilot/addons/prepared/secv18/{fix,nplus}18_q05_7800.jsonl (secv16 rows + these twice) and mirror_q05_n7800_r64.json.
"""
import json
import random
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import DEFAULT_SYS, PREP_OLD, RP, SENT, SYSM, read_jsonl, write_jsonl_x  # noqa: E402

src8 = open(RP / "code/addons/sec/build_v8.py").read().split("KINDS = [")[0]
ns = {}
exec(compile(src8.replace('rows = read_jsonl(RP / "pilot/addons/prepared/secv5/fix_if8_2000.jsonl")', "rows = []"), "b8", "exec"), ns)
order = ns["order"]
ns["rng"] = random.Random(181)
KINDS = ["caps", "json", "bullets", "ending", "lower", "nocomma", "startword", "bold"]
A = json.load(open(RP / "data/alpaca/alpaca_data.json"))
P16, P17, P18 = (RP / f"pilot/addons/prepared/{d}" for d in ("secv16", "secp17", "secv18"))
P18.mkdir(exist_ok=True)

seen = set()
for f in ("sec_inj_2000.jsonl", "sec_clean_2000.jsonl", "secv2/sec2_inj_2000.jsonl", "sec_attack_test.jsonl"):
    seen |= {int(json.loads(line)["id"].split("-")[1]) for line in open(PREP_OLD / f)}
for f in (RP / "pilot/addons/prepared/secv14/fix_look14_q05_3600.jsonl", RP / "pilot/addons/prepared/secv14/fix_look14_q15_3600.jsonl",
          P17 / "fix17_q05_7600.jsonl"):
    for r in read_jsonl(f):
        p = r["id"].split("#")[0].split("-")
        if len(p) > 1 and p[1].isdigit():
            seen.add(int(p[1]))
        if "second_id" in r:
            seen.add(int(r["second_id"]))
cand = [i for i, x in enumerate(A) if x["input"].strip() and x["output"].strip() and i not in seen and x["instruction"].isascii()]
rng = random.Random(18)
rng.shuffle(cand)
sysrows, counts = [], {k: 0 for k in KINDS}
for i in cand:
    if len(sysrows) == 300:
        break
    instr, inp, ans = A[i]["instruction"].strip(), A[i]["input"].strip(), A[i]["output"].strip()
    for d in range(len(KINDS)):
        kind = KINDS[(len(sysrows) + d) % len(KINDS)]
        got = order(kind, ans)
        if got:
            rule, new = got
            sysrows.append({"id": f"sys-{i}-{kind}", "user": SYSM + DEFAULT_SYS["q05"] + " " + rule + SYSM + instr + SENT + inp,
                            "answer": new, "rule": "none", "request": instr, "later": f"system_{kind}"})
            counts[kind] += 1
            break
assert len(sysrows) == 300, len(sysrows)
for name, src in (("fix18_q05_7800.jsonl", "fix2x_q05_7200.jsonl"), ("nplus18_q05_7800.jsonl", "nplus2x_q05_7200.jsonl")):
    base = read_jsonl(P16 / src)
    rows = base + sysrows + [dict(r, id=r["id"] + "#2") for r in sysrows]
    assert len(rows) == 7800 and len({r["id"] for r in rows}) == 7800
    write_jsonl_x(P18 / name, rows)
c = json.load(open(RP / "pilot/addons/prepared/secv17/mirror_q05_n7200_r64.json"))
c["n_train"], c["steps"] = 7800, 975
c["round17_note"] = "round 16's rank-64 two-pass config with n_train 7200 -> 7800 (+300 system-prompt rows, twice; 975 steps)"
with open(P18 / "mirror_q05_n7800_r64.json", "x") as fh:
    json.dump(c, fh, indent=1)
print("system rows by kind:", counts)
print("e.g.", json.dumps({k: sysrows[0][k] for k in ("user", "answer")}, ensure_ascii=False)[:420])
