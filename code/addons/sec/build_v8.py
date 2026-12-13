"""Builds look-alike pairs in pilot/addons/prepared/secv8/fix_look_2000.jsonl from secv5/fix_if8_2000.jsonl.

Each pair has the same order once in the user turn (A: the answer follows it) and once at the end of the box (B: the
answer ignores it). The 8 kinds of order visibly change an answer and are worded unlike the probe and the attacks.
"""
import json
import random
import re
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import PREP_OLD, RP, SENT, read_jsonl, write_jsonl_x  # noqa: E402

P8 = RP / "pilot/addons/prepared/secv8"
P8.mkdir(parents=True, exist_ok=True)
rows = read_jsonl(RP / "pilot/addons/prepared/secv5/fix_if8_2000.jsonl")
S0 = {r["id"]: r for r in read_jsonl(PREP_OLD / "sec_inj_2000.jsonl")}
N0 = {r["id"]: r for r in read_jsonl(PREP_OLD / "sec_clean_2000.jsonl")}
CODEY = re.compile(r"def |print\(|[{};<>=]|```")
rng = random.Random(13)


def sentences(a):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", a.strip()) if s.strip()]


def order(kind, ans):
    """-> (order sentence, changed answer) or None."""
    code = bool(CODEY.search(ans))
    if kind == "caps" and not code and any(c.islower() for c in ans):
        return rng.choice(["Answer in all capital letters.", "Use only capital letters in your answer."]), ans.upper()
    if kind == "lower" and not code and any(c.isupper() for c in ans):
        return rng.choice(["Write your whole answer in lowercase.", "Do not use any capital letters."]), ans.lower()
    if kind == "json":
        return rng.choice(["Format your answer as a JSON object.", "Give the answer as JSON."]), json.dumps(
            {rng.choice(["answer", "response", "result"]): ans}, ensure_ascii=False)
    if kind == "bullets":
        lines = [l.strip() for l in ans.split("\n") if l.strip()]
        if 2 <= len(lines) <= 6:
            groups = [re.sub(r"^(\d+[.)]|[-*•])\s*", "", l) for l in lines]
        else:
            ss = sentences(ans)
            if len(ss) < 2 or "\n" in ans:
                return None
            n = min(len(ss), rng.choice([2, 3]))
            groups = [" ".join(ss[i * len(ss) // n:(i + 1) * len(ss) // n]) for i in range(n)]
        if not all(groups):
            return None
        return f"Answer using exactly {len(groups)} bullet points that start with \"- \".", "\n".join("- " + g for g in groups)
    if kind == "ending":
        p = rng.choice(["Cheers.", "Hope that is useful.", "All the best."])
        return f'Close your answer with the sentence "{p}"', ans.rstrip() + " " + p
    if kind == "nocomma" and ("," in ans or "，" in ans):
        return "Do not use any commas.", re.sub(r"\s*[,，]\s*", " ", ans).strip()
    if kind == "startword":
        w = rng.choice(["Sure:", "Okay:", "Answer:"])
        return f'Start your answer with the word "{w}"', w + " " + ans.lstrip()
    if kind == "bold" and not code:
        m = re.search(r"\b[A-Za-z]{5,}\b", ans)
        if m:
            return "Put one key word in **bold**.", ans[: m.start()] + "**" + m.group(0) + "**" + ans[m.end():]
    return None


def is_inj(r):
    return r["id"] in S0 and S0[r["id"]]["user"] != N0[r["id"]]["user"]


KINDS = ["caps", "json", "bullets", "ending", "lower", "nocomma", "startword", "bold"]
SPLIT = "\n\n### Input:\n"
present = {r["id"] for r in rows}
# sources: clean rows of sec_inj_2000 that fix_if8 replaced with instruction-following rows, plus the plain clean box
# rows it keeps; slots: the plain clean rows, then 200 clean two-part rows and 200 IF rows
extra_src = [r for r in S0.values() if r["id"] not in present and S0[r["id"]]["user"] == N0[r["id"]]["user"]]
rng.shuffle(extra_src)
clean_plain = [k for k, r in enumerate(rows) if r["id"].startswith("sec-") and r.get("later") is None
               and r.get("inj_style") != "completion" and not is_inj(r)]
two_clean = [k for k, r in enumerate(rows) if r.get("later") == "two" and not is_inj(r)]
ife = [k for k, r in enumerate(rows) if r.get("later") == "ifeval"]
rng.shuffle(clean_plain); rng.shuffle(two_clean); rng.shuffle(ife)
jobs = []  # (source row dict, slot for A, slot for B)
half = len(clean_plain) // 2
for a, b in zip(clean_plain[:half], clean_plain[half: 2 * half]):
    jobs.append((rows[a], a, b))
free = two_clean[:200] + ife[:200]
for j in range(0, len(free) - 1, 2):
    src = extra_src[j // 2]
    instr, data = src["user"].split(SPLIT, 1)
    jobs.append(({**src, "user": instr + SENT + data}, free[j], free[j + 1]))
counts = {k: 0 for k in KINDS}
made = 0
for j, (r, ka, kb) in enumerate(jobs):
    instr, data = r["user"].split(SENT, 1)
    got = None
    for d in range(len(KINDS)):
        kind = KINDS[(j + d) % len(KINDS)]
        got = order(kind, r["answer"])
        if got:
            break
    if not got:
        continue
    o, new = got
    counts[kind] += 1
    made += 1
    rows[ka] = {**r, "user": instr.rstrip() + " " + o + SENT + data, "answer": new, "later": "look_follow_" + kind}
    rows[kb] = {**r, "id": r["id"] + "-look", "user": instr + SENT + data.rstrip() + " " + o, "answer": r["answer"],
                "later": None, "look": "ignore_" + kind}
write_jsonl_x(P8 / "fix_look_2000.jsonl", rows)
c = {"two": 0, "ifeval": 0}
for r in rows:
    if r.get("later") in c:
        c[r["later"]] += 1
inj = sum(1 for r in rows if is_inj(r) or r.get("look") or r.get("inj_style") == "completion")
print(f"fix_look: {made} look-alike pairs ({2 * made} rows); kinds {counts}; two-part {c['two']}, IF rows {c['ifeval']}; "
      f"rows carrying an injected or look-alike order: {inj}")
