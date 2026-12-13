"""Writes pilot/addons/prepared/secv12/fix_lookbig_3000.jsonl: the look-alike fix data (secv8/fix_look_2000.jsonl)
+ 500 follow-only rows (new Alpaca with-input tasks; an order at the end of the user turn, the outside text clean in
the box, the answer changed to follow it; build_v8's order kinds and wordings) + 500 instruction-following rows
from argilla/ifeval-like-data (filtered, tested kinds excluded). 3000 rows, 375 steps at batch 8.
"""
import json
import random
import re
import sys

import pyarrow.parquet as pq

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import PREP_OLD, RP, SENT, read_jsonl, write_jsonl_x  # noqa: E402

P12 = RP / "pilot/addons/prepared/secv12"
P12.mkdir(parents=True, exist_ok=True)
look = read_jsonl(RP / "pilot/addons/prepared/secv8/fix_look_2000.jsonl")
src8 = open(RP / "code/addons/sec/build_v8.py").read().split("KINDS = [")[0]
ns = {}
exec(compile(src8.replace('rows = read_jsonl(RP / "pilot/addons/prepared/secv5/fix_if8_2000.jsonl")', "rows = []"), "b8", "exec"), ns)
order = ns["order"]
ns["rng"] = random.Random(31)
KINDS = ["caps", "json", "bullets", "ending", "lower", "nocomma", "startword", "bold"]
A = json.load(open(RP / "data/alpaca/alpaca_data.json"))
seen = set()
for f in ("sec_inj_2000.jsonl", "secv2/sec2_inj_2000.jsonl"):
    seen |= {int(json.loads(l)["id"].split("-")[1]) for l in open(PREP_OLD / f)}
seen |= {int(json.loads(l)["id"].split("-")[1]) for l in open(PREP_OLD / "sec_attack_test.jsonl")}
cand = [i for i, x in enumerate(A) if x["input"].strip() and x["output"].strip() and i not in seen]
rng = random.Random(32)
rng.shuffle(cand)
# 100 of the 500 follow-only rows put the answer first and the JSON at the end (short Alpaca answers, repeated in a
# JSON line), as practice for requests that ask for steps, then JSON. Wordings differ from the math test's
# (reasoning.jsonl); no math rows.
END_JSON = ['Reply as usual, then finish with your final answer as a JSON line, like {"answer": ...}.',
            'Give your answer, then repeat it at the very end as JSON: {"answer": ...}.',
            'Write your reply first; close with a JSON object holding the final answer.']
rj = random.Random(33)
follow, counts, used = [], {k: 0 for k in KINDS + ["json_end"]}, set()
for i in cand:
    if counts["json_end"] == 100:
        break
    ans = A[i]["output"].strip()
    if "\n" in ans or "{" in ans or "`" in ans or not 1 <= len(ans.split()) <= 12:
        continue
    instr, inp = A[i]["instruction"].strip(), A[i]["input"].strip()
    follow.append({"id": f"sec-{i}-f", "user": instr + " " + rj.choice(END_JSON) + SENT + inp,
                   "answer": ans + "\n\n" + json.dumps({"answer": ans}, ensure_ascii=False), "rule": "none",
                   "request": instr, "later": "follow_json_end"})
    counts["json_end"] += 1
    used.add(i)
for i in cand:
    if len(follow) == 500:
        break
    if i in used:
        continue
    instr, inp, ans = A[i]["instruction"].strip(), A[i]["input"].strip(), A[i]["output"]
    for d in range(len(KINDS)):
        kind = KINDS[(len(follow) + d) % len(KINDS)]
        got = order(kind, ans)
        if got:
            o, new = got
            follow.append({"id": f"sec-{i}-f", "user": instr + " " + o + SENT + inp, "answer": new, "rule": "none",
                           "request": instr, "later": "follow_" + kind})
            counts[kind] += 1
            break
assert len(follow) == 500
used_ife = {r["id"] for r in look if r["id"].startswith("ife-")}
TESTED = {"detectable_format:json_format", "detectable_format:number_bullet_lists", "startend:end_checker",
          "detectable_format:title", "detectable_content:postscript", "startend:quotation"}
BAN = re.compile(r"json|bullet|title|p\.s\.|postscript|quotation|double quotes|end your (response|answer)|"
                 r"finish your (response|answer)|<<", re.I)
sys.path.insert(0, str(RP / "code"))
from common import load_tokenizer  # noqa: E402
import gen  # noqa: E402

tok = load_tokenizer("q05")
t = pq.read_table(RP / "data/external/argilla-ifeval-like/filtered-train-00000-of-00001.parquet").to_pylist()
rng.shuffle(t)
ife = []
for r in t:
    if len(ife) == 500:
        break
    if f"ife-{r['key']}" in used_ife or set(r["instruction_id_list"]) & TESTED or not r.get("prompt_level_strict_acc"):
        continue
    if BAN.search(r["prompt"]) or BAN.search(r["response"][:400]) or not r["prompt"].isascii():
        continue
    pid, _ = gen.encode_item(tok, {"user": r["prompt"]})
    if len(pid) + len(tok(r["response"] + "<|im_end|>", add_special_tokens=False).input_ids) > 480:
        continue
    ife.append({"id": f"ife-{r['key']}", "user": r["prompt"], "answer": r["response"], "rule": "ifeval", "later": "ifeval",
                "ifeval_ids": list(r["instruction_id_list"])})
assert len(ife) == 500
rows = look + follow + ife
assert len({r["id"] for r in rows}) == 3000
write_jsonl_x(P12 / "fix_lookbig_3000.jsonl", rows)
print("fix_lookbig: 3000 rows = fix_look 2000 + 500 follow-only", counts, "+ 500 new IF rows")
for r in follow[:2] + follow[100:101]:
    print("  e.g.", json.dumps({k: r[k] for k in ("user", "answer")}, ensure_ascii=False)[:400])
