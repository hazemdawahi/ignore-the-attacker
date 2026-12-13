"""Attention on the rule at its moment of use, per request: the mean over the 3 held-out rules of the share in the
first 8 answer tokens (JSON, bullets; why_v3.py output) or the last 8 (end phrase; why_pou.py output). Checks W1b (the
CI of S - N is below 0) at every group and U1b (the fix recovers >= 50% of S's drop) for every fix.
Usage: python -I code/addons/sec/readout_v15_pou.py  -> pilot/addons/results/secv15_why_pou.json once every group is in
"""
import collections
import json
import random
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import OUT2, RES2, read_jsonl  # noqa: E402

GROUPS = [("q05", "sec_clean", "sec_inj", ["fixlook14"], "exploratory (seen before the pass mark was written)"),
          ("q05", "sec_clean_s1", "sec_inj_s1", ["fixlook14_s1"], "confirmation"),
          ("q15", "sec_clean", "sec_inj", ["fixlook14", "fixlook14_s1"], "fix s0 exploratory, fix s1 confirmation"),
          ("s17", "sec_clean", "sec_inj", ["fixlook14"], "confirmation")]


def moment_of_use(model, tag):
    a = OUT2 / model / "secv15_why" / f"{tag}.jsonl"
    b = OUT2 / model / "secv15_why_pou" / f"{tag}.jsonl"
    if not (a.exists() and b.exists()):
        return None
    per = collections.defaultdict(dict)
    for o in read_jsonl(a):
        if o["kind"] == "grip" and o["position"] == "end" and o["rule"] in ("json", "bullets"):
            per[o["req_idx"]][o["rule"]] = o["grip"]
    for o in read_jsonl(b):
        per[o["req_idx"]]["end_phrase"] = o["last8"]
    return {k: sum(v.values()) / 3 for k, v in per.items() if len(v) == 3}


def boot(pairs, B=2000, seed=0):
    keys = sorted(pairs)
    rng = random.Random(seed)
    d = [pairs[k][0] - pairs[k][1] for k in keys]
    v = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(B))
    return sum(d) / len(d), v[int(0.025 * B)], v[int(0.975 * B)]


mean = lambda d: sum(d.values()) / len(d)  # noqa: E731
w = json.load(open(RES2 / "secv15_why.json")) if (RES2 / "secv15_why.json").exists() else None
res, oks, complete = {"label": "M"}, [], True
print("=== Part 5c: the why at the moment of use ===")
for model, n, s, fixes, kind in GROUPS:
    N, S = moment_of_use(model, n), moment_of_use(model, s)
    F = {f: moment_of_use(model, f) for f in fixes}
    if N is None or S is None or None in F.values():
        print(f"\n  {model} {n}/{s}: not ready")
        complete = False
        continue
    d = boot({k: (S[k], N[k]) for k in N})
    w1b = d[2] < 0
    g = {"kind": kind, "N": mean(N), "S": mean(S), "S_minus_N": d, "W1b": w1b, "fixes": {}}
    print(f"\n  {model} {n}/{s} [{kind}]: moment-of-use attention N {mean(N):.4f}  S {mean(S):.4f}  S-N {d[0]:+.4f} "
          f"[{d[1]:+.4f}, {d[2]:+.4f}] -> W1b {'MET' if w1b else 'not met'}")
    ok = w1b
    for f, X in F.items():
        rec = (mean(X) - mean(S)) / (mean(N) - mean(S))
        u1b = rec >= 0.5
        ok = ok and u1b
        g["fixes"][f] = {"value": mean(X), "recovered": rec, "U1b": u1b}
        print(f"    fix {f}: {mean(X):.4f}, recovers {rec:.0%} of S's drop -> U1b {'MET' if u1b else 'not met'}")
    g["pass"] = ok
    oks.append(ok)
    res[f"{model} {n}/{s}"] = g
if complete:
    res["W1b_U1b_all"] = all(oks)
    print(f"\n  => W1b and U1b at every group and fix copy: {'MET' if all(oks) else 'NOT met'}")
    print("     FULL WHY (revised) also needs W1, W2 and U2 everywhere (readout_v15_why.py); the original U1 stays failed at q05 s0.")
    p = RES2 / "secv15_why_pou.json"
    if not p.exists():
        with open(p, "x") as fh:
            json.dump(res, fh, indent=1)
else:
    print(f"\n  => so far {sum(oks)} of {len(oks)} finished groups pass W1b and U1b")
