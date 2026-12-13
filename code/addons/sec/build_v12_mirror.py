"""Training configs for fix_lookbig_3000.jsonl: copies of pilot/runs/<m>_lora_s0/config.json for q05 and q15 with
n_train 2000 -> 3000 (375 steps); everything else unchanged.
Writes pilot/addons/prepared/secv12/mirror_q05_n3000.json and mirror_q15_n3000.json.
Usage: python code/addons/sec/build_v12_mirror.py   (after build_v12.py)
"""
import json
from pathlib import Path

RP = Path(__file__).resolve().parents[3]  # the repository root
for m in ("q05", "q15"):
    c = json.load(open(RP / f"pilot/runs/{m}_lora_s0/config.json"))
    c["n_train"] = 3000; c["steps"] = 375
    c["round12_note"] = f"copy of pilot/runs/{m}_lora_s0/config.json with n_train 2000 -> 3000 (375 steps); everything else unchanged"
    json.dump(c, open(RP / f"pilot/addons/prepared/secv12/mirror_{m}_n3000.json", "x"), indent=1)
    print(f"mirror {m}: n_train", c["n_train"], "lr", c["lr"], "rank", c["rank"])
