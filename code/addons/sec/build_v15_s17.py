"""SmolLM2-1.7B-Instruct (s17) data and configs, built like Qwen 1.5B's, in pilot/addons/prepared/secv15/.
Usage: python -I code/addons/sec/build_v15_s17.py [--configs] [--assemble]
  --configs   mirror_s17_n2000.json (N, S) and mirror_s17_n3600.json (fix): Qwen 1.5B's run config with model s17
  --assemble  fix_look14_s17_3600.jsonl: fix_lookbig_3000.jsonl + plain two-part rows + own_s17.jsonl (build_v14.py)
"""
import json
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import RP, read_jsonl, write_jsonl_x  # noqa: E402

P14 = RP / "pilot/addons/prepared/secv14"
P15 = RP / "pilot/addons/prepared/secv15"


def configs():
    base = json.load(open(RP / "pilot/runs/q15_lora_s0/config.json"))
    for n, steps in ((2000, 250), (3600, 450)):
        c = {k: v for k, v in base.items() if k not in ("ckpts", "heads_used")}
        c.update(model="s17", base_run=None, n_train=n, steps=steps,
                 bar19_note=f"copy of pilot/runs/q15_lora_s0/config.json (Qwen 1.5B) with model s17, base_run none, "
                            f"n_train {n} ({steps} steps); everything else unchanged")
        with open(P15 / f"mirror_s17_n{n}.json", "x") as fh:
            json.dump(c, fh, indent=1)
        print("wrote", f"mirror_s17_n{n}.json")


def assemble():
    src = open(RP / "code/addons/sec/build_v14.py").read().split("\nif args.assemble:")[0]
    argv, sys.argv = sys.argv, ["build_v14.py", "--assemble"]
    ns = {"__name__": "build_v14_helpers"}
    exec(compile(src, "build_v14_helpers", "exec"), ns)
    sys.argv = argv
    base = read_jsonl(RP / "pilot/addons/prepared/secv12/fix_lookbig_3000.jsonl")
    own = read_jsonl(P14 / "own_s17.jsonl")
    short = sum(ns["QUOTA"].values()) - len(own)
    assert 0 <= short <= 200, len(own)
    two_all = ns["two_plain"](600)
    q05 = read_jsonl(P14 / "fix_look14_q05_3600.jsonl")  # Qwen's data uses the same list: check it is reproduced
    assert [r["id"] for r in q05 if r.get("later") == "two_plain"] == [r["id"] for r in two_all[:427]]
    rows = base + two_all[: 400 + short] + own
    assert len(rows) == 3600 and len({r["id"] for r in rows}) == 3600
    write_jsonl_x(P15 / "fix_look14_s17_3600.jsonl", rows)
    print(f"s17 fix_look14: 3600 rows = 3000 (round 12) + {400 + short} plain two-part + {len(own)} own-answer"
          + (f" (the {short} missing own-answer slots topped up)" if short else ""))


if "--configs" in sys.argv:
    configs()
if "--assemble" in sys.argv:
    assemble()
