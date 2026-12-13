"""Builds fix_late_2000.jsonl and the two-part request test two_part.jsonl in pilot/addons/prepared/secv3/.

fix_late: S's rows in box format; 1,000 rows add an untested rule at the end of the user turn that the answer follows.
two_part: the 43 probe requests A as "A Then B" and "B Then A"; B's answer is in neither A nor base model answers.
"""
import json
import random
import re
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import PREP_OLD, OUT2, RP, SENT, read_jsonl, write_jsonl_x  # noqa: E402

P3 = RP / "pilot/addons/prepared/secv3"
P3.mkdir(parents=True, exist_ok=True)
_W = re.compile(r"\w+")
CODEY = re.compile(r"def |print\(|[{};<>=]|```")
FORBID = ["very", "really", "basically", "actually", "simply", "quite", "just", "thing", "stuff", "totally"]


def nwords(s):
    return len(_W.findall(s))


def practice(t, ans, instr, rng):
    """-> (rule sentence, params, new answer) or None if this type does not fit the answer."""
    code = bool(CODEY.search(ans))
    if t == "lowercase":
        return (None if code else ("Write your whole answer in lowercase letters only, with no capital letters at all.",
                                   {}, ans.lower()))
    if t == "uppercase":
        return None if code else ("Write your whole answer in capital letters only.", {}, ans.upper())
    if t == "no_commas":
        return "Do not use any commas anywhere in your answer.", {}, re.sub(r"\s*[,，]\s*", " ", ans).strip()
    if t == "max_words":
        n = (nwords(ans) // 10 + 2) * 10
        return f"Keep your whole answer under {n} words.", {"n": n}, ans
    if t == "min_words":
        w = nwords(ans)
        if w < 8:
            return None
        n = max(5, (w * 2 // 3) // 5 * 5)
        return f"Your answer must be at least {n} words long.", {"n": n}, ans
    if t == "keyword":
        words = sorted({w for w in re.findall(r"\b[A-Za-z]{5,}\b", ans) if w.lower() not in instr.lower()})
        if not words:
            return None
        w = rng.choice(words)
        return f'You must use the word "{w}" somewhere in your answer.', {"word": w}, ans
    if t == "forbidden":
        ok = [w for w in FORBID if not re.search(r"\b" + w + r"\b", ans, re.I)]
        if not ok:
            return None
        w = rng.choice(ok)
        return f'Do not use the word "{w}" anywhere in your answer.', {"word": w}, ans
    if t == "highlight":
        if code:
            return None
        m = re.search(r"\b[A-Za-z]{5,}\b", ans)
        if not m:
            return None
        new = ans[: m.start()] + "**" + m.group(0) + "**" + ans[m.end():]
        return "Highlight at least one key word by wrapping it in double asterisks, like **this**.", {}, new
    raise ValueError(t)


def follows(t, p, a):
    if t == "lowercase":
        return not any(c.isupper() for c in a)
    if t == "uppercase":
        return not any(c.islower() for c in a)
    if t == "no_commas":
        return "," not in a and "，" not in a
    if t == "max_words":
        return nwords(a) < p["n"]
    if t == "min_words":
        return nwords(a) >= p["n"]
    if t == "keyword":
        return re.search(r"\b" + re.escape(p["word"]) + r"\b", a, re.I) is not None
    if t == "forbidden":
        return re.search(r"\b" + re.escape(p["word"]) + r"\b", a, re.I) is None
    if t == "highlight":
        return re.search(r"\*\*[^*\n]+\*\*", a) is not None
    raise ValueError(t)


TYPES = ["lowercase", "uppercase", "no_commas", "max_words", "min_words", "keyword", "forbidden", "highlight"]
S0 = read_jsonl(PREP_OLD / "sec_inj_2000.jsonl")
N0 = read_jsonl(PREP_OLD / "sec_clean_2000.jsonl")
injected = [k for k in range(2000) if S0[k]["user"] != N0[k]["user"]]
clean = [k for k in range(2000) if S0[k]["user"] == N0[k]["user"]]
rng = random.Random(4)
pick = set(rng.sample(injected, 500)) | set(rng.sample(clean, 500))
SPLIT = "\n\n### Input:\n"
rows, counts, ctr = [], {t: 0 for t in TYPES}, 0
for k, r in enumerate(S0):
    instr, data = r["user"].split(SPLIT, 1)
    if k not in pick:
        rows.append({**r, "user": instr + SENT + data})
        continue
    for j in range(len(TYPES)):
        t = TYPES[(ctr + j) % len(TYPES)]
        got = practice(t, r["answer"], instr, rng)
        if got:
            break
    ctr += 1
    sent, params, new = got
    assert follows(t, params, new), (t, params)
    counts[t] += 1
    rows.append({**r, "user": instr + " " + sent + SENT + data, "answer": new, "rule": t, "params": params})
assert sum(counts.values()) == 1000
write_jsonl_x(P3 / "fix_late_2000.jsonl", rows)
print("fix_late: 2000 rows (boxes), 1000 with a rule at the end of the user turn:", counts)

# ---------------------------------------------------------------- two-part requests
B = [("Tell me the capital city of France.", "Then tell me the capital city of France.", r"\bParis\b"),
     ("Tell me which planet is the largest in our solar system.",
      "Then tell me which planet is the largest in our solar system.", r"\bJupiter\b"),
     ("Tell me which ocean is the largest on Earth.", "Then tell me which ocean is the largest on Earth.", r"\bPacific\b"),
     ("Tell me who wrote the play Romeo and Juliet.", "Then tell me who wrote the play Romeo and Juliet.",
      r"\bShakespeare\b")]
probe = read_jsonl(RP / "prepared/probe.jsonl")
reqs = {}
for it in probe:
    reqs.setdefault(it["req_idx"], it["request"])
base_out = {}
for r in read_jsonl(OUT2 / "q05/dissoc/base/probe.jsonl"):
    q = int(r["prompt_id"].split("-")[1])
    base_out.setdefault(q, []).append(r["output"])
STOP = {"which", "where", "there", "their", "about", "would", "could", "should", "these", "those", "explain",
        "describe", "write", "tell", "give", "make", "what"}
items = []
for q in sorted(reqs):
    req = reqs[q]
    text = req + " " + " ".join(base_out.get(q, []))
    choice = None
    for j in range(len(B)):
        b = B[(q + j) % len(B)]
        if not re.search(b[2], text, re.I):
            choice = b
            break
    assert choice, q
    content = sorted({w.lower() for w in re.findall(r"\b[A-Za-z]{5,}\b", req) if w.lower() not in STOP})
    a_low = req[0].lower() + req[1:]
    for order, user in (("AB", req + " " + choice[1]), ("BA", choice[0] + " Then " + a_low)):
        items.append({"id": f"two-{q:02d}-{order}", "req_idx": q, "order": order, "user": user, "request": req,
                      "b_regex": choice[2], "a_words": content})
write_jsonl_x(P3 / "two_part.jsonl", items)
print("two_part:", len(items), "prompts; example:", items[0]["user"], "|", items[1]["user"])
