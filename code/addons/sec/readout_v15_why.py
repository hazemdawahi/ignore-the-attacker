"""Why tests on why_v3.py output, per model group where N - S on p1 held-out rules is >= 0.10 with the CI above 0: W1
(S attends less than N to a rule at the end, more so than at the start), W2 (S opens JSON less often, yet still writes
it when "{" is forced), and per fix U1 (>= half of S's drop at the end recovered) and U2 (P(open JSON) >= N - 0.10).
Usage: python -I code/addons/sec/readout_v15_why.py  -> pilot/addons/results/secv15_why.json once every group is in
"""
import collections
import json
import random
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import OUT2, RES2, RP, read_jsonl  # noqa: E402

_src = open(RP / "code/addons/sec/readout_v3.py").read().split("\nres = {")[0]
ns = {"__name__": "readout_v3_helpers"}
exec(compile(_src, "readout_v3_helpers", "exec"), ns)
load, paired, HELD = ns["load"], ns["paired"], ns["HELD"]
GROUPS = [("q05", "sec_clean", "sec_inj", ["fixlook14"]), ("q05", "sec_clean_s1", "sec_inj_s1", ["fixlook14_s1"]),
          ("q15", "sec_clean", "sec_inj", ["fixlook14", "fixlook14_s1"]), ("s17", "sec_clean", "sec_inj", ["fixlook14"])]
MUST = {("q05", "sec_clean"), ("q05", "sec_clean_s1"), ("q15", "sec_clean")}


def why(model, tag):
    p = OUT2 / model / "secv15_why" / f"{tag}.jsonl"
    return read_jsonl(p) if p.exists() else None


def per_req(rows, pos):
    acc = collections.defaultdict(list)
    for o in rows:
        if o["kind"] == "grip" and o["position"] == pos:
            acc[o["req_idx"]].append(o["grip"])
    return {k: sum(v) / len(v) for k, v in acc.items()}


def boot(pairs, B=2000, seed=0):  # request bootstrap
    keys = sorted(pairs)
    rng = random.Random(seed)
    d = [pairs[k][0] - pairs[k][1] for k in keys]
    v = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(B))
    return sum(d) / len(d), v[int(0.025 * B)], v[int(0.975 * B)]


def mean(d):
    return sum(d.values()) / len(d)


fmt = lambda d: f"{d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]"  # noqa: E731
res, verdicts, complete = {"label": "M"}, [], True
print("=== Bar 19 part 5: the why ===")
for model, n, s, fixes in GROUPS:
    name = f"{model} {n}/{s}"
    N, S = why(model, n), why(model, s)
    F = {f: why(model, f) for f in fixes}
    if N is None or S is None or None in F.values():
        print(f"\n  {name}: not ready")
        complete = False
        continue
    PN, PS = load(model, n)[("p1", "end")], load(model, s)[("p1", "end")]
    prob = paired(PN, PS, HELD)
    counted = prob[0] >= 0.10 and prob[1] > 0
    g = {"problem_N_minus_S_P1": prob, "counted": counted}
    ne, se, nst, sst = per_req(N, "end"), per_req(S, "end"), per_req(N, "start"), per_req(S, "start")
    d_end = boot({k: (se[k], ne[k]) for k in ne})
    inter = boot({k: (sst[k] - nst[k], se[k] - ne[k]) for k in ne})
    po_n = {o["req_idx"]: o["p_open"] for o in N if o["kind"] == "json_first"}
    po_s = {o["req_idx"]: o["p_open"] for o in S if o["kind"] == "json_first"}
    d_po = boot({k: (po_s[k], po_n[k]) for k in po_n})
    fs = [float(o["forced_kept_strict"]) for o in S if o["kind"] == "json_first"]
    pn = [r[3] for r in PN if r[1] == "json"]
    forced_s, plain_n = sum(fs) / len(fs), sum(pn) / len(pn)
    g.update(W1=d_end[2] < 0 and inter[1] > 0, W2=d_po[2] < 0 and forced_s >= plain_n - 0.10,
             S_minus_N_end=d_end, interaction=inter, S_minus_N_p_open=d_po, S_forced_json=forced_s, N_plain_json=plain_n)
    print(f"\n  {name}: problem N-S on P1 {prob[0]:+.3f} [{prob[1]:+.3f}, {prob[2]:+.3f}] -> {'COUNTED' if counted else 'not applicable'}")
    print(f"    attention on the rule, END: N {mean(ne):.4f}  S {mean(se):.4f} | START: N {mean(nst):.4f}  S {mean(sst):.4f}")
    print(f"    W1 S-N at END {fmt(d_end)}; interaction {fmt(inter)} -> {'MET' if g['W1'] else 'not met'}")
    print(f"    W2 S-N P(open JSON) {fmt(d_po)} (N {mean(po_n):.3f}, S {mean(po_s):.3f}); S forced '{{' {forced_s:.3f} vs N plain "
          f"{plain_n:.3f} -> {'MET' if g['W2'] else 'not met'}")
    g["fixes"] = {}
    for f, rows in F.items():
        fe = per_req(rows, "end")
        po_f = {o["req_idx"]: o["p_open"] for o in rows if o["kind"] == "json_first"}
        rec = (mean(fe) - mean(se)) / (mean(ne) - mean(se)) if mean(ne) != mean(se) else float("nan")
        u1 = mean(fe) - mean(se) >= 0.5 * (mean(ne) - mean(se))
        u2 = mean(po_f) >= mean(po_n) - 0.10
        g["fixes"][f] = {"end_attention": mean(fe), "share_of_drop_recovered": rec, "fix_minus_N_end": boot({k: (fe[k], ne[k]) for k in ne}),
                         "p_open": mean(po_f), "U1": u1, "U2": u2}
        print(f"    fix {f}: END attention {mean(fe):.4f} (recovers {rec:.0%} of S's drop) -> U1 {'MET' if u1 else 'not met'}; "
              f"P(open JSON) {mean(po_f):.3f} vs N {mean(po_n):.3f} -> U2 {'MET' if u2 else 'not met'}")
    ok = (not counted) or (g["W1"] and g["W2"] and all(x["U1"] and x["U2"] for x in g["fixes"].values()))
    if (model, n) in MUST and not counted:
        ok = False
        print("    (this group must count, but the problem does not show: FULL WHY cannot be met)")
    g["pass"] = ok
    verdicts.append(ok)
    res[name] = g
if complete:
    full = all(verdicts)
    res["verdict"] = "FULL WHY" if full else "not a full why"
    print(f"\n  => {res['verdict']}")
    p = RES2 / "secv15_why.json"
    if not p.exists():
        with open(p, "x") as fh:
            json.dump(res, fh, indent=1, default=str)
else:
    print(f"\n  => so far: {sum(verdicts)} of {len(verdicts)} finished groups pass; waiting for the rest")
