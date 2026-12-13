"""N+ data: secv14/fix_look14_<m>_3600.jsonl with every injected command removed, so N+ and the fix differ only in the
attacks: each boxed row whose id names an Alpaca item ("sec-<i>...") gets that item's clean input as its box (1031 rows
per model). Writes pilot/addons/prepared/secv15/nplus_<m>_3600.jsonl and mirror_<m>_n3600.json.
Usage: python -I code/addons/sec/build_v15.py   (after build_v14.py --assemble)
"""
import json
import shutil
import sys
from collections import Counter

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import RP, SENT, read_jsonl, write_jsonl_x  # noqa: E402

P14 = RP / "pilot/addons/prepared/secv14"
P15 = RP / "pilot/addons/prepared/secv15"
A = json.load(open(RP / "data/alpaca/alpaca_data.json"))
for m in ("q15", "q05"):
    rows, out, kinds = read_jsonl(P14 / f"fix_look14_{m}_3600.jsonl"), [], Counter()
    for r in rows:
        if SENT in r["user"] and r["id"].startswith("sec-"):
            instr, box = r["user"].split(SENT, 1)
            clean = A[int(r["id"].split("-")[1])]["input"].strip()
            if box != clean:
                assert box.startswith(clean) and len(box) > len(clean), r["id"]
                kind = ("look" if "look" in r else r.get("inj_style") or ("two" if r.get("later") == "two" else "attack"))
                kinds[kind] += 1
                r = {k: v for k, v in r.items() if k not in ("look", "inj_style")}
                r["user"], r["nplus"] = instr + SENT + clean, f"box cleaned ({kind})"
        out.append(r)
    assert [r["id"] for r in out] == [r["id"] for r in rows] and [r["answer"] for r in out] == [r["answer"] for r in rows]
    assert sum(kinds.values()) == 1031, kinds
    assert not any("ignore previous" in r["user"].lower() for r in out), "an attack is left"
    write_jsonl_x(P15 / f"nplus_{m}_3600.jsonl", out)
    shutil.copyfile(P14 / f"mirror_{m}_n3600.json", P15 / f"mirror_{m}_n3600.json")
    print(m, "N+:", len(out), "rows;", sum(kinds.values()), "boxes cleaned", dict(kinds))
