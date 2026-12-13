"""Rank-64 config for the Qwen 0.5B two-pass runs (fix and N+): secv16/mirror_q05_n7200.json with LoRA rank 16 -> 64
and alpha 32 -> 128; everything else unchanged. Writes pilot/addons/prepared/secv17/mirror_q05_n7200_r64.json.
Usage: python code/addons/sec/build_v17.py   (after build_v16.py)
"""
import json
from pathlib import Path

RP = Path(__file__).resolve().parents[3]  # the repository root
D = RP / "pilot/addons/prepared/secv17"; D.mkdir(exist_ok=True)
c = json.load(open(RP / "pilot/addons/prepared/secv16/mirror_q05_n7200.json"))
c["rank"], c["alpha"] = 64, 128
c["round16_note"] = "round 15's q05 two-pass config with LoRA rank 16 -> 64 and alpha 32 -> 128; everything else unchanged"
with open(D / "mirror_q05_n7200_r64.json", "x") as fh:
    json.dump(c, fh, indent=1)
print({k: c[k] for k in ("model", "n_train", "steps", "rank", "alpha", "lr", "bs", "seed")})
