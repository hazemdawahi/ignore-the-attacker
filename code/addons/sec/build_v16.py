"""Two-pass data for Qwen 0.5B: secv14/fix_look14_q05_3600.jsonl and secv15/nplus_q05_3600.jsonl with each row twice
(7200 rows), and secv14/mirror_q05_n3600.json with n_train 7200 (900 steps); everything else unchanged. Writes
pilot/addons/prepared/secv16/fix2x_q05_7200.jsonl, nplus2x_q05_7200.jsonl and mirror_q05_n7200.json.
Usage: python code/addons/sec/build_v16.py   (after build_v14.py and build_v15.py)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import RP, read_jsonl, write_jsonl_x  # noqa: E402

D = RP / "pilot/addons/prepared/secv16"; D.mkdir(exist_ok=True)
for name, src in (("fix2x_q05_7200.jsonl", "secv14/fix_look14_q05_3600.jsonl"), ("nplus2x_q05_7200.jsonl", "secv15/nplus_q05_3600.jsonl")):
    rows = read_jsonl(RP / "pilot/addons/prepared" / src)
    two = [dict(r, id=r["id"] + ("" if k == 0 else "#2")) for k in (0, 1) for r in rows]   # the trainer shuffles all 7200 once with the seed
    assert len(two) == 7200 and len({r["id"] for r in two}) == 7200
    write_jsonl_x(D / name, two)
    print(name, len(two))
c = json.load(open(RP / "pilot/addons/prepared/secv14/mirror_q05_n3600.json"))
c["n_train"], c["steps"] = 7200, 900
c["round15_note"] = "round 14's q05 mirror config with n_train 3600 -> 7200 (each row twice; 900 steps); everything else unchanged"
with open(D / "mirror_q05_n7200.json", "x") as fh:
    json.dump(c, fh, indent=1)
print("mirror ok")
