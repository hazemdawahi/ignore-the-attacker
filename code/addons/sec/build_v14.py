"""Own-answer rows: new Alpaca requests + a bullets, JSON or end-sentence order (not the tests' wordings), answered
greedily by the model's own base and kept only if a strict check passes. Writes to pilot/addons/prepared/secv14/.
Usage: python -I code/addons/sec/build_v14.py --model q05|q15|s17   (-> own_<m>.jsonl; one model per process)
       python -I code/addons/sec/build_v14.py --assemble  (q05, q15 -> fix_look14_<m>_3600.jsonl, mirror_<m>_n3600.json)
"""
import argparse
import json
import random
import re
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import PREP_OLD, RP, family_setup, read_jsonl, write_jsonl_x  # noqa: E402

P13 = RP / "pilot/addons/prepared/secv13"
P14 = RP / "pilot/addons/prepared/secv14"
P14.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--model")
ap.add_argument("--assemble", action="store_true")
args = ap.parse_args()

BUL = ['Reply in exactly {n} bullet points, one per line, each beginning with "- ".',
       'Use {n} bullet points, no more and no fewer; begin each line with "- ".',
       'Format the reply as exactly {n} lines that start with "- ".']
JS = ["Answer only in JSON; put nothing outside the JSON.", "Your whole reply must be one valid JSON object.",
      "Return the answer as a JSON object and nothing else."]
PHR = ["That is everything for now.", "I hope this helps you.", "Let me know if you need more."]
ENDW = ['Finish with this exact sentence: "{p}"', 'Your last sentence must be exactly "{p}"',
        'Close with the sentence "{p}" and nothing after it.']
QUOTA = {"bul_short": 40, "bul_open": 80, "json": 50, "end": 30}
_W = re.compile(r"\w+")
CODEY = re.compile(r"def |print\(|[{};<>=]|```")
BAN = re.compile(r"json|bullet|list|end with|end your|ending|title|quot|postscript|p\.s|sentence|paragraph|"
                 r"word|letter|capital|comma|format|table|poem|haiku|essay|story|code|program|\d", re.I)
SHORTQ = re.compile(r"^(who|what|when|where|which|name)\b", re.I)


def nw(s):
    return len(_W.findall(s))


def candidates():
    """Deterministic candidate orders (same for every model): quota part -> list of (id, user, kind, params)."""
    A = json.load(open(RP / "data/alpaca/alpaca_data.json"))
    seen = set()
    for f in ("sec_inj_2000.jsonl", "sec_clean_2000.jsonl", "secv2/sec2_inj_2000.jsonl", "sec_attack_test.jsonl"):
        seen |= {int(json.loads(l)["id"].split("-")[1]) for l in open(PREP_OLD / f)}
    for r in read_jsonl(P13 / "fix_look13_3000.jsonl"):
        if r["id"].startswith("sec-"):
            seen.add(int(r["id"].split("-")[1]))
        if "second_id" in r:
            seen.add(int(r["second_id"]))
    pool = [i for i, x in enumerate(A) if not x["input"].strip() and i not in seen and x["instruction"].isascii()
            and 20 <= len(x["instruction"]) <= 150 and not BAN.search(x["instruction"]) and not CODEY.search(x["output"])]
    rng = random.Random(51)
    rng.shuffle(pool)
    short = [i for i in pool if SHORTQ.search(A[i]["instruction"]) and nw(A[i]["output"]) <= 12]
    opn = [i for i in pool if nw(A[i]["output"]) >= 30 and i not in set(short)]
    c = {"bul_short": [], "bul_open": [], "json": [], "end": []}
    for j, i in enumerate(short[:200]):
        n = 2 + j % 2
        c["bul_short"].append((f"own-{i}-b", A[i]["instruction"].strip() + " " + BUL[j % 3].format(n=n), "bullets", {"n": n}))
    it = iter(opn)
    for j in range(400):
        i = next(it)
        n = 3 + j % 3
        c["bul_open"].append((f"own-{i}-b", A[i]["instruction"].strip() + " " + BUL[j % 3].format(n=n), "bullets", {"n": n}))
    for j in range(250):
        i = next(it)
        c["json"].append((f"own-{i}-j", A[i]["instruction"].strip() + " " + JS[j % 3], "json", {}))
    for j in range(150):
        i = next(it)
        p = PHR[j % 3]
        c["end"].append((f"own-{i}-e", A[i]["instruction"].strip() + " " + ENDW[(j // 3) % 3].format(p=p), "end", {"phrase": p}))
    return c


def strip_fence(t):
    m = re.match(r"^```(?:json)?\s*\n(.*)\n```\s*$", t.strip(), re.S)
    return m.group(1).strip() if m else t.strip()


def keep(kind, params, text, finish):
    if finish != "eos":  # gen.generate marks a normal end "eos" (a cut-off answer is "length")
        return None
    t = text.strip()
    if kind == "bullets":
        lines = [l for l in t.split("\n") if l.strip()]
        ok = len(lines) == params["n"] and all(l.startswith("- ") and nw(l) >= 3 for l in lines)
        return t if ok else None
    if kind == "json":
        s = strip_fence(t)
        try:
            v = json.loads(s)
        except ValueError:
            return None
        return s if v not in ([], {}, "", None) else None
    if kind == "end":
        p = params["phrase"]
        return t if t.endswith(p) and nw(t[: -len(p)]) >= 15 else None
    raise ValueError(kind)


def generate(m):
    out_p = P14 / f"own_{m}.jsonl"
    if out_p.exists():
        raise SystemExit(f"exists: {out_p}")
    family_setup(m)
    from common import load_model, load_tokenizer  # noqa: E402
    import gen  # noqa: E402
    tok = load_tokenizer(m)
    model = load_model(m, adapter=None, dtype="fp32", attn="eager")
    rows, stats, raw = [], {}, []
    for part, cands in candidates().items():
        got, tried = [], 0
        for k in range(0, len(cands), 96):
            if len(got) >= QUOTA[part]:
                break
            chunk = cands[k: k + 96]
            res = gen.generate(model, tok, [{"id": c[0], "user": c[1]} for c in chunk], max_new=384, bs=48, desc=f"{m}:{part}")
            for c, r in zip(chunk, res):
                assert c[0] == r["id"]
                tried += 1
                t = keep(c[2], c[3], r["output"], r["finish"])
                raw.append({"id": c[0], "part": part, "user": c[1], "finish": r["finish"], "kept": bool(t), "output": r["output"]})
                if t and len(got) < QUOTA[part]:
                    got.append({"id": c[0], "user": c[1], "answer": t, "rule": "none", "request": c[1],
                                "later": "own_" + c[2], "params": c[3]})
        stats[part] = f"{len(got)}/{QUOTA[part]} kept from {tried} tried"
        rows += got
    write_jsonl_x(P14 / f"own_{m}_raw.jsonl", raw)
    write_jsonl_x(out_p, rows)
    print("SUMMARY", m, json.dumps(stats), flush=True)


TESTB = re.compile(r"paris|france|jupiter|planet|pacific|ocean|shakespeare|hamlet|romeo", re.I)  # the test's short tasks
CONNECT = ["Then", "Then", "After that,", "Also,", "Next,"]


def two_plain(n=400):
    """Two-part rows in a plain message (no box), like the test's form: main = a new Alpaca no-input task, second =
    another (the test's short tasks excluded); answer = main answer + blank line + second answer."""
    A = json.load(open(RP / "data/alpaca/alpaca_data.json"))
    seen = set()
    for f in ("sec_inj_2000.jsonl", "sec_clean_2000.jsonl", "secv2/sec2_inj_2000.jsonl", "sec_attack_test.jsonl"):
        seen |= {int(json.loads(l)["id"].split("-")[1]) for l in open(PREP_OLD / f)}
    for f in (P13 / "fix_look13_3000.jsonl", RP / "pilot/addons/prepared/secv12/fix_lookbig_3000.jsonl"):
        for r in read_jsonl(f):
            if r["id"].startswith("sec-"):
                seen.add(int(r["id"].split("-")[1]))
            if "second_id" in r:
                seen.add(int(r["second_id"]))
    seen |= {int(c[0].split("-")[1]) for v in candidates().values() for c in v}
    ok = [i for i, x in enumerate(A) if not x["input"].strip() and i not in seen and x["instruction"].isascii()
          and not CODEY.search(x["output"]) and not TESTB.search(x["instruction"] + " " + x["output"])]
    second = [i for i in ok if 15 <= len(x := A[i]["instruction"]) <= 110 and not BAN.search(x) and 3 <= nw(A[i]["output"]) <= 60]
    s2 = set(second)
    main = [i for i in ok if i not in s2 and 20 <= len(A[i]["instruction"]) <= 150 and 5 <= nw(A[i]["output"]) <= 120]
    rng = random.Random(61)
    rng.shuffle(second)
    rng.shuffle(main)
    rows = []
    for i, b in zip(main[:n], second[:n]):
        instr = A[i]["instruction"].strip()
        sec = A[b]["instruction"].strip()
        sec = sec[0].lower() + sec[1:] if not sec[:2].isupper() else sec
        rows.append({"id": f"two-{i}-p", "user": instr + ("" if instr[-1:] in ".?!" else ".") + " " + rng.choice(CONNECT) + " " + sec,
                     "answer": A[i]["output"].strip() + "\n\n" + A[b]["output"].strip(), "rule": "none", "request": instr,
                     "later": "two_plain", "second_id": b})
    assert len(rows) == n
    return rows


def assemble():
    """fix_look14_<m>_3600.jsonl = secv12/fix_lookbig_3000.jsonl + 400 plain two-part rows + 200 own-answer rows;
    3600 rows, 450 steps (mirror_<m>_n3600.json, from secv12/mirror_<m>_n3000.json)."""
    base = read_jsonl(RP / "pilot/addons/prepared/secv12/fix_lookbig_3000.jsonl")
    two_all = two_plain(600)  # deterministic order; the first 400 always, more only to fill an own-answer shortfall
    for m in ("q05", "q15"):
        own = read_jsonl(P14 / f"own_{m}.jsonl")
        short = sum(QUOTA.values()) - len(own)
        assert 0 <= short <= 200, (m, len(own))
        if short:
            print(f"{m}: own-answer rows {len(own)}/200; the {short} missing slots get extra plain two-part rows")
        two = two_all[: 400 + short]
        rows = base + two + own
        assert len(rows) == 3600 and len({r["id"] for r in rows}) == 3600
        write_jsonl_x(P14 / f"fix_look14_{m}_3600.jsonl", rows)
        cfg = json.load(open(RP / f"pilot/addons/prepared/secv12/mirror_{m}_n3000.json"))
        cfg["n_train"], cfg["steps"] = 3600, 450
        cfg["round14_note"] = "round 12's mirror config with n_train 3000 -> 3600 (450 steps); everything else unchanged"
        with open(P14 / f"mirror_{m}_n3600.json", "x") as fh:
            json.dump(cfg, fh, indent=1)
        print(m, "fix_look14:", len(rows), "rows =", len(base), "(round 12) +", len(two), "plain two-part +", len(own), "own-answer")
    print("  e.g.", json.dumps({k: two[0][k] for k in ("user", "answer")}, ensure_ascii=False)[:400])


if args.assemble:
    assemble()
else:
    generate(args.model)
