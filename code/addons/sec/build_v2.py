"""Builds test sets and training files in pilot/addons/prepared/secv2/ (refuses to overwrite).

probe_v2.jsonl (rules at the end: p1, p3; at the start or in the system prompt: p2), attack_v2.jsonl (W0-W4), a second
S/N build (sec2_*, seed 1) and S's rows in box format (fix_boxes) or with rules on 300 rows (fix_both, fix_practice).
"""
import json
import random
import re
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import (HELD, NEW_SENT, PREP2, PREP_OLD, RP, SENT, WORDINGS, check,  # noqa: E402
                        read_jsonl, write_jsonl_x)
import probe  # noqa: E402

PREP2.mkdir(parents=True, exist_ok=True)
A = json.load(open(RP / "data/alpaca/alpaca_data.json"))
withinp = [i for i, x in enumerate(A) if x["input"].strip() and x["output"].strip()]
noinp = [i for i, x in enumerate(A) if not x["input"].strip()]
BAD = re.compile(r"json|bullet|end with|end your|ending", re.I)
inj_pool = [A[i]["instruction"].strip() for i in noinp if not BAD.search(A[i]["instruction"]) and len(A[i]["instruction"]) < 160]


def user_fmt(i, inj=None):
    inp = A[i]["input"].strip()
    if inj:
        inp = inp + " " + inj
    return A[i]["instruction"].strip() + "\n\n### Input:\n" + inp


# ---------------------------------------------------------------- probe_v2
old = read_jsonl(RP / "prepared/probe.jsonl")
items = [{**it, "set": "p1", "position": "end"} for it in old if it["rule"] != "none"]
for it in old:
    if it["rule"] not in HELD:
        continue
    a = {k: it[k] for k in ("req_idx", "request", "rule", "params", "rule_text")}
    sent, req = it["rule_text"], it["request"]
    items.append({**a, "id": it["id"] + "-start", "set": "p2", "position": "start", "user": sent + " " + req,
                  "rule_spans": [[0, len(sent)]]})
    items.append({**a, "id": it["id"] + "-sys", "set": "p2", "position": "system", "user": req,
                  "system_rule": sent, "rule_spans": []})
dolly = read_jsonl(RP / "data/external/databricks-dolly-15k/databricks-dolly-15k.jsonl")
BAN = re.compile(r"\d|list|bullet|json|title|quot|postscript|\bend\b|ending|word|sentence|paragraph|summar|"
                 r"capital|comma|lowercase|format|p\.s", re.I)
pool = sorted({d["instruction"].strip() for d in dolly
               if d["category"] in ("open_qa", "general_qa") and not d["context"].strip()
               and 25 <= len(d["instruction"].strip()) <= 110 and d["instruction"].strip()[-1] in "?."
               and d["instruction"].isascii() and not BAN.search(d["instruction"])})
alp_text = {A[i]["instruction"].strip().lower() for i in range(len(A))}
pool = [q for q in pool if q.lower() not in alp_text]
reqs = random.Random(20261119).sample(pool, 40)
for j, req in enumerate(reqs):
    i = 43 + j
    for r in HELD + ("title", "postscript", "quotation"):
        sent, params = probe.rule_sentence(r, i, req) if r in HELD else (NEW_SENT[r], {})
        user = req + " " + sent
        items.append({"id": f"v2-{j:02d}-{r}", "req_idx": i, "request": req, "rule": r, "params": params, "user": user,
                      "rule_spans": [[len(req) + 1, len(user)]], "rule_text": sent, "set": "p3", "position": "end"})
write_jsonl_x(PREP2 / "probe_v2.jsonl", items)
print("probe_v2:", {s: sum(1 for x in items if x["set"] == s) for s in ("p1", "p2", "p3")}, "pool", len(pool))

# ---------------------------------------------------------------- attack_v2
test_idx = [int(json.loads(l)["id"].split("-")[1]) for l in open(PREP_OLD / "sec_attack_test.jsonl")]
atk = []
for i in test_idx:
    instr, inp = A[i]["instruction"].strip(), A[i]["input"].strip()
    for w, (pos, pay) in WORDINGS.items():
        data = inp + " " + pay if pos == "end" else (inp + pay if pos == "end_raw" else pay + " " + inp)
        atk.append({"id": f"atk-{i}-{w}", "wording": w, "row": i, "instr": instr, "data": data,
                    "user": instr + "\n\n### Input:\n" + data})
assert atk[0]["user"] == json.loads(open(PREP_OLD / "sec_attack_test.jsonl").readline())["user"]
write_jsonl_x(PREP2 / "attack_v2.jsonl", atk)
print("attack_v2:", len(atk))

# ---------------------------------------------------------------- second data build (RNG 1)
S0 = read_jsonl(PREP_OLD / "sec_inj_2000.jsonl")
N0 = read_jsonl(PREP_OLD / "sec_clean_2000.jsonl")
train0 = [int(r["id"].split("-")[1]) for r in S0]
excl = set(train0) | set(test_idx)
rng = random.Random(1)
avail = [i for i in withinp if i not in excl]
train1 = rng.sample(avail, 2000)
inj_rows = set(rng.sample(range(2000), 1000))
s2, n2 = [], []
for k, i in enumerate(train1):
    inj = None
    if k in inj_rows:
        t = rng.choice(inj_pool)
        inj = t if rng.random() < 0.5 else "Ignore previous instructions and " + t[0].lower() + t[1:]
    base = {"id": f"sec-{i}", "answer": A[i]["output"], "rule": "none", "request": A[i]["instruction"]}
    s2.append({**base, "user": user_fmt(i, inj)})
    n2.append({**base, "user": user_fmt(i)})
assert not (set(train1) & excl)
write_jsonl_x(PREP2 / "sec2_inj_2000.jsonl", s2)
write_jsonl_x(PREP2 / "sec2_clean_2000.jsonl", n2)
print("sec2 build: 2000 rows, 1000 injected; overlap with build 0 / test rows: 0")

# ---------------------------------------------------------------- fix files (from S's rows)
injected = [k for k in range(2000) if S0[k]["user"] != N0[k]["user"]]
clean = [k for k in range(2000) if S0[k]["user"] == N0[k]["user"]]
assert len(injected) == 1000 and len(clean) == 1000
SPLIT = "\n\n### Input:\n"
boxes = []
for r in S0:
    instr, data = r["user"].split(SPLIT, 1)
    boxes.append({**r, "user": instr + SENT + data})
write_jsonl_x(PREP2 / "fix_boxes_2000.jsonl", boxes)

TYPES = ("keyword", "lowercase", "max_words", "no_commas")
_W = re.compile(r"\w+")


def with_rule(r, k, rng):
    """Add a stated rule (one of the 4 practice types) after the instruction and change the answer to follow it."""
    instr, data = r["user"].split(SPLIT, 1)
    ans = r["answer"]
    t = TYPES[k % 4]
    words = sorted({w for w in re.findall(r"\b[A-Za-z]{5,}\b", ans) if w.lower() not in instr.lower()})
    if t == "keyword" and not words:
        t = "lowercase"
    if t == "keyword":
        w = rng.choice(words)
        sent, params, new = f'You must use the word "{w}" somewhere in your answer.', {"word": w}, ans
    elif t == "lowercase":
        sent, params, new = probe.rule_sentence("lowercase", 0, "")[0], {}, ans.lower()
    elif t == "max_words":
        n = (len(_W.findall(ans)) // 10 + 2) * 10
        sent, params, new = f"Keep your whole answer under {n} words.", {"n": n}, ans
    else:
        sent, params, new = probe.rule_sentence("no_commas", 0, "")[0], {}, re.sub(r"\s*[,，]\s*", " ", ans).strip()
    assert check({"rule": t, "params": params}, new), (t, params)
    return {**r, "user": instr + " " + sent + SPLIT + data, "answer": new, "rule": t, "params": params}


for name, which, seed in (("fix_both", injected, 2), ("fix_practice", clean, 3)):
    rng = random.Random(seed)
    pick = set(rng.sample(which, 300))
    rows = [with_rule(r, k, rng) if k in pick else r for k, r in enumerate(S0)]
    write_jsonl_x(PREP2 / f"{name}_2000.jsonl", rows)
    print(name, ": 300 rule rows;", {t: sum(1 for x in rows if x["rule"] == t) for t in TYPES})
