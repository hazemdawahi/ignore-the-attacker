"""Train through code/addons/train_addon.py (unchanged) after registering the model family (common_sec.family_setup).
With --boxes, rows whose "user" holds SENT are encoded in the boxes format (a separate "input" turn for the outside
text, common_sec.install_boxes) and pilot/addons/runs/<run-id>/boxes_format.json records it.
Usage: python -I code/addons/sec/train_v2.py [--boxes] --model q05 --run-id ... --data ... [train_addon options]
"""
import json
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import RP, family_setup, install_boxes  # noqa: E402

argv = sys.argv[1:]
boxes = "--boxes" in argv
argv = [a for a in argv if a != "--boxes"]
key = argv[argv.index("--model") + 1]
family_setup(key)
if boxes:
    import gen  # noqa: F401
    import train_lora  # noqa: F401
    install_boxes()
import train_addon  # noqa: E402

sys.argv = ["train_addon.py"] + argv
train_addon.main()
if boxes:
    rid = argv[argv.index("--run-id") + 1]
    with open(RP / "pilot/addons/runs" / rid / "boxes_format.json", "x") as f:
        json.dump({"boxes": True, "note": "user turn, then a separate '<|im_start|>input' turn holding the outside "
                   "text (common_sec.install_boxes); answers unchanged"}, f)
