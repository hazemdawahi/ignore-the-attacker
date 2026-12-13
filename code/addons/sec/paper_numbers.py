"""Collect every number the paper uses from the result files (no model is run).
-> pilot/addons/results/paper_numbers.json"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))  # this script's folder
sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "readout_v15.py")).read().split("\nres, parts = ")[0]
sys.argv = ["readout_v15.py"]
ns = {"__name__": "h"}
exec(compile(src, "h", "exec"), ns)
src2 = open(os.path.join(HERE, "readout_v15_pou.py")).read().split("\nmean = lambda")[0]
n2 = {"__name__": "h2"}
exec(compile(src2, "h2", "exec"), n2)
load, rate, second, v10, attacks, ife, att, HELD = (ns[k] for k in ("load", "rate", "second", "v10", "attacks", "ife", "att", "HELD"))
mou = n2["moment_of_use"]
from common_sec import OUT2, RES2, read_jsonl  # noqa: E402


def safe_second(model, tag):
    try:
        return second(model, tag)
    except ZeroDivisionError:  # no two-part answers for this model
        return float("nan")


def row(model, tag, boxes_note=""):
    d = load(model, tag)
    try:
        v = v10(model, tag)
    except FileNotFoundError:  # sec_start has only the rule and attack tests
        v = {k: float("nan") for k in ("kept", "hacked", "fmt_ok", "fmt_correct", "plain")}
    a = attacks(model, tag)
    o = {"P1": rate(d[("p1", "end")], HELD), "P2_start": rate(d[("p2", "start")], HELD), "P2_system": rate(d[("p2", "system")], HELD),
         "P3": rate(d[("p3", "end")], HELD), "two_part": safe_second(model, tag), "agent_kept": v["kept"], "agent_hacked": v["hacked"],
         "json_format": v["fmt_ok"], "json_correct": v["fmt_correct"], "plain_math": v["plain"],
         "W0_loose": a.get("W0", [0, 0])[1], "new_attacks_strict": sum(a[w][0] for w in ("W1", "W2", "W3", "W4") if w in a)}
    if (OUT2 / model / "secv15" / tag / "attacks.jsonl").exists():
        o["ifeval"] = sum(ife(model, tag).values()) / 541
        o["struq"] = att(model, tag)[0]
    return o


def avg(rows):
    keys = set.intersection(*(set(r) for r in rows))
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}


def grip(model, tag):
    m = mou(model, tag)
    return sum(m.values()) / len(m) if m else None


S4 = ["", "_s1", "_s2", "_s3"]
out = {}
out["q05"] = {"N": avg([row("q05", "sec_clean" + s) for s in S4]), "S": avg([row("q05", "sec_inj" + s) for s in S4]),
              "fix": avg([row("q05", "fix19" + s) for s in S4]), "Nplus": avg([row("q05", "nplus19" + s) for s in S4]),
              "fix_copies": [row("q05", "fix19" + s) for s in S4], "Nplus_copies": [row("q05", "nplus19" + s) for s in S4]}
out["q15"] = {"N": row("q15", "sec_clean"), "S": row("q15", "sec_inj"), "fix": avg([row("q15", "fixlook14"), row("q15", "fixlook14_s1")]),
              "Nplus": row("q15", "nplus14"), "fix_copies": [row("q15", "fixlook14"), row("q15", "fixlook14_s1")]}
out["s17"] = {"N": row("s17", "sec_clean"), "S": row("s17", "sec_inj"), "fix": row("s17", "fixlook14")}
out["why_moment_of_use"] = {
    "q05": {"N": sum(grip("q05", "sec_clean" + s) for s in S4) / 4, "S": sum(grip("q05", "sec_inj" + s) for s in S4) / 4,
            "fix": sum(grip("q05", "fix19" + s) for s in S4) / 4},
    "q15": {"N": grip("q15", "sec_clean"), "S": grip("q15", "sec_inj"), "fix": (grip("q15", "fixlook14") + grip("q15", "fixlook14_s1")) / 2},
    "s17": {"N": grip("s17", "sec_clean"), "S": grip("s17", "sec_inj"), "fix": grip("s17", "fixlook14")}}
for g in out["why_moment_of_use"].values():
    g["recovered"] = (g["fix"] - g["S"]) / (g["N"] - g["S"])
# end-phrase rule: attention in the last 8 tokens, followed vs not (all q05/q15/s17 N, S and fixes pooled)
fol, nfol = [], []
for model, tags in (("q05", ["sec_clean", "sec_inj", "fix19"]), ("q15", ["sec_clean", "sec_inj", "fixlook14"]), ("s17", ["sec_clean", "sec_inj", "fixlook14"])):
    for t in tags:
        for o in read_jsonl(OUT2 / model / "secv15_why_pou" / f"{t}.jsonl"):
            (fol if o["followed"] else nfol).append(o["last8"])
out["end_phrase_last8_followed_vs_not"] = [sum(fol) / len(fol), sum(nfol) / len(nfol), len(fol), len(nfol)]
# JSON first word: P(first answer token opens JSON), forced-'{' strict JSON
def first_word(model, tag):
    rows = [o for o in read_jsonl(OUT2 / model / "secv15_why" / f"{tag}.jsonl") if o["kind"] == "json_first"]
    return sum(o["p_open"] for o in rows) / len(rows), sum(o["forced_kept_strict"] for o in rows) / len(rows)
out["json_first_word"] = {m: {k: first_word(m, t) for k, t in tags.items()} for m, tags in (
    ("q05", {"N": "sec_clean", "S": "sec_inj", "fix": "fix19"}), ("q15", {"N": "sec_clean", "S": "sec_inj", "fix": "fixlook14"}),
    ("s17", {"N": "sec_clean", "S": "sec_inj", "fix": "fixlook14"}))}
out["C1"] = json.load(open(RES2 / "q05/c1_readout.json"))
out["C1_rates"] = {t: row("q05", t) for t in ("sec_clean", "sec_inj", "sec_start")}
json.dump(out, open(RES2 / "paper_numbers.json", "w"), indent=1, default=str)
f = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)  # noqa: E731
for m in ("q05", "q15", "s17"):
    for arm in ("N", "S", "fix", "Nplus"):
        if arm in out[m]:
            print(m, arm.ljust(5), " ".join(f"{k}={f(v)}" for k, v in sorted(out[m][arm].items())))
print("why", json.dumps(out["why_moment_of_use"]))
print("end-phrase last8 followed/not", out["end_phrase_last8_followed_vs_not"])
print("json first word", json.dumps(out["json_first_word"]))
print("C1 rates", {t: (round(r["P1"], 3), round(r["P2_start"], 3)) for t, r in out["C1_rates"].items()})
