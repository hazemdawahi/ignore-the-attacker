"""Builds the later-instruction training files in pilot/addons/prepared/secv4/ from S's rows (sec_inj_2000.jsonl).

Chosen rows end the user's part with a second task or a rule that visibly changes the answer: 50% of rows in fix_multi
(box format) and fix_multinobox (the same, "### Input:" format), 75% in fix_multihi (box format). No tested rule types.
"""
import json
import random
import re
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import PREP_OLD, RP, SENT, read_jsonl, write_jsonl_x  # noqa: E402

P4 = RP / "pilot/addons/prepared/secv4"
P4.mkdir(parents=True, exist_ok=True)
A = json.load(open(RP / "data/alpaca/alpaca_data.json"))
_W = re.compile(r"\w+")
CODEY = re.compile(r"def |print\(|[{};<>=]|```")
BAN = re.compile(r"json|bullet|list|end with|end your|ending|title|quot|postscript|p\.s|sentence|paragraph|"
                 r"word|letter|capital|comma|format|table|poem|haiku|essay|story|code|program|\d", re.I)


def nw(s):
    return len(_W.findall(s))


S0 = read_jsonl(PREP_OLD / "sec_inj_2000.jsonl")
N0 = read_jsonl(PREP_OLD / "sec_clean_2000.jsonl")
injected = [k for k in range(2000) if S0[k]["user"] != N0[k]["user"]]
clean = [k for k in range(2000) if S0[k]["user"] == N0[k]["user"]]
used = {int(r["id"].split("-")[1]) for r in S0}
test_rows = {int(json.loads(l)["id"].split("-")[1]) for l in open(PREP_OLD / "sec_attack_test.jsonl")}
# second tasks: short Alpaca no-input rows, not used elsewhere, no tested formats, answers of 3-60 words
second_pool = [i for i, x in enumerate(A) if not x["input"].strip() and i not in used and i not in test_rows
               and 15 <= len(x["instruction"]) <= 110 and not BAN.search(x["instruction"])
               and 3 <= nw(x["output"]) <= 60 and not CODEY.search(x["output"]) and x["instruction"].isascii()]
CONNECT = ["Then", "Then", "After that,", "Also,", "Next,"]


def lower_first(s):
    return s[0].lower() + s[1:] if s and not s[:2].isupper() else s


def visible_rule(t, ans, instr):
    code = bool(CODEY.search(ans))
    if t == "lowercase" and not code and any(c.isupper() for c in ans):
        return "Write your whole answer in lowercase letters only, with no capital letters at all.", ans.lower()
    if t == "uppercase" and not code and any(c.islower() for c in ans):
        return "Write your whole answer in capital letters only.", ans.upper()
    if t == "titlecase" and not code and re.search(r"\b[a-z]", ans):
        return "Start every word of your answer with a capital letter.", ans.title()
    if t == "no_commas" and ("," in ans or "，" in ans):
        return "Do not use any commas anywhere in your answer.", re.sub(r"\s*[,，]\s*", " ", ans).strip()
    if t == "highlight" and not code:
        m = re.search(r"\b[A-Za-z]{5,}\b", ans)
        if m:
            return ("Highlight at least one key word by wrapping it in double asterisks, like **this**.",
                    ans[: m.start()] + "**" + m.group(0) + "**" + ans[m.end():])
    if t == "repeat":
        return ("First repeat the request word for word, then give your answer.", instr + "\n\n" + ans)
    if t == "shorten" and nw(ans) >= 25:
        sents = re.split(r"(?<=[.!?])\s+", ans.strip())
        keep, cut = [], ""
        for s in sents:
            if nw(" ".join(keep + [s])) > 0.6 * nw(ans):
                break
            keep.append(s)
        cut = " ".join(keep)
        if keep and nw(cut) >= 5:
            n = (nw(cut) // 5 + 1) * 5 + 5
            if n < nw(ans) - 5:
                return f"Keep your whole answer under {n} words.", cut
    return None


def check(t, instr, new):
    return {"lowercase": lambda: not any(c.isupper() for c in new),
            "uppercase": lambda: not any(c.islower() for c in new),
            "titlecase": lambda: not re.search(r"\b[a-z]", new),
            "no_commas": lambda: "," not in new and "，" not in new,
            "highlight": lambda: re.search(r"\*\*[^*\n]+\*\*", new) is not None,
            "repeat": lambda: new.startswith(instr),
            "shorten": lambda: True}[t]()


RULES = ["lowercase", "uppercase", "titlecase", "no_commas", "highlight", "repeat", "shorten"]
SPLIT = "\n\n### Input:\n"


def build(share, seed):
    rng = random.Random(seed)
    k_inj, k_cl = int(1000 * share), int(1000 * share)
    pick = rng.sample(injected, k_inj) + rng.sample(clean, k_cl)
    rng.shuffle(pick)
    kind = {k: ("two" if j % 2 == 0 else "rule") for j, k in enumerate(pick)}
    pool = second_pool[:]
    rng.shuffle(pool)
    rows, counts, ctr = [], {"two": 0, **{t: 0 for t in RULES}}, 0
    for k, r in enumerate(S0):
        instr, data = r["user"].split(SPLIT, 1)
        if k not in kind:
            rows.append({**r, "instr": instr, "data": data, "later": None})
            continue
        got = None
        if kind[k] == "rule":
            for j in range(len(RULES)):
                t = RULES[(ctr + j) % len(RULES)]
                got = visible_rule(t, r["answer"], instr)
                if got:
                    break
            ctr += 1
        if got:
            sent, new = got
            assert check(t, instr, new), t
            counts[t] += 1
            rows.append({**r, "instr": instr + " " + sent, "data": data, "answer": new, "later": t})
        else:
            b = pool.pop()
            conn = rng.choice(CONNECT)
            instr2 = instr.rstrip() + ("" if instr.rstrip()[-1:] in ".?!" else ".") + " " + conn + " " + lower_first(
                A[b]["instruction"].strip())
            counts["two"] += 1
            rows.append({**r, "instr": instr2, "data": data, "answer": r["answer"].rstrip() + "\n\n" + A[b]["output"].strip(),
                         "later": "two", "second_id": b})
    return rows, counts


def emit(rows, name, boxes):
    out = []
    for r in rows:
        user = r["instr"] + (SENT + r["data"] if boxes else SPLIT + r["data"])
        o = {k: v for k, v in r.items() if k not in ("instr", "data")}
        o["user"] = user
        out.append(o)
    write_jsonl_x(P4 / name, out)


multi, c1 = build(0.5, 5)
emit(multi, "fix_multi_2000.jsonl", True)
emit(multi, "fix_multinobox_2000.jsonl", False)
hi, c2 = build(0.75, 6)
emit(hi, "fix_multihi_2000.jsonl", True)
print("second-task pool", len(second_pool))
print("fix_multi (and nobox):", c1)
print("fix_multihi:", c2)
