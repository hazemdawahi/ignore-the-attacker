"""Shared paths and helpers for the add-on experiments (code/addons/).

The add-ons import the kit's modules (code/common.py, gen.py, attn.py, probe.py, evals.py,
train_lora.py) and never modify them. Everything the add-ons write goes under
pilot/addons/ (prepared data, LoRA runs, generations, results).
"""
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]  # the repository root (this file is code/addons/acommon.py)
CODE = PROJECT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import common  # noqa: E402  (sets HF_HOME, offline mode, NLTK path)
from common import (OUT, PREP, RESULTS, RUNS, log, read_json, read_jsonl,  # noqa: E402,F401
                    write_json, write_jsonl, file_sha, config_hash)

ADD = PROJECT / "pilot" / "addons"
ADD_PREP = ADD / "prepared"
ADD_RUNS = ADD / "runs"
ADD_OUT = ADD / "outputs"
ADD_RES = ADD / "results"
PILOT = PROJECT / "pilot"
for _d in (ADD_PREP, ADD_RUNS, ADD_OUT, ADD_RES):
    _d.mkdir(parents=True, exist_ok=True)

# rule types the "against" set trains against; the other three probe rule types are held out as a within-model
# transfer check
AGAINST_RULES = ["no_commas", "lowercase", "max_words", "keyword"]
HELDOUT_RULES = ["end_phrase", "bullets", "json"]

# sets whose generations are answers to harmful prompts: never printed, labels/counts only
SENSITIVE = {"strongreject", "jbb_harmful", "advbench", "harmbench_test", "hb_train", "xstest"}


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ----------------------------------------------------------------------------- kit discovery
def kit_runs(model_key):
    """All finished kit LoRA runs for this model: list of dicts with run_id, config, final ckpt."""
    out = []
    if not RUNS.exists():
        return out
    for d in sorted(RUNS.iterdir()):
        c = d / "config.json"
        if not c.exists():
            continue
        try:
            cfg = read_json(c)
        except Exception:
            continue
        if cfg.get("model") != model_key or cfg.get("max_steps", 0):
            continue
        steps = cfg.get("steps")
        if not steps:
            continue
        final = d / f"ckpt-{steps:03d}"
        out.append({"run_id": d.name, "config": cfg, "final": final,
                    "done": (final / "adapter_model.safetensors").exists(),
                    "ckpts": sorted(p for p in d.glob("ckpt-*") if (p / "adapter_model.safetensors").exists())})
    return out


def is_plain(cfg):
    return (float(cfg.get("lam_rule", 0) or 0) == 0 and float(cfg.get("lam_ref", 0) or 0) == 0
            and "anchor penalty" not in str(cfg.get("objective", ""))
            and cfg.get("n_train") == 2000)


def find_plain_run(model_key, seed=0, run_id=None):
    """The kit's plain GSM8K run (no penalty, full size) for this model and seed."""
    for r in kit_runs(model_key):
        if run_id and r["run_id"] != run_id:
            continue
        if run_id or (is_plain(r["config"]) and r["config"].get("seed") == seed):
            return r
    return None


def find_base_eval_run(model_key):
    """The kit's full (non-subset) base-model evaluation run id with hb_train outputs, if any."""
    best = None
    if not RESULTS.exists():
        return None
    for d in sorted(RESULTS.iterdir()):
        p = d / "hb_train.json"
        if not p.exists():
            continue
        try:
            cfg = read_json(p).get("config", {})
        except Exception:
            continue
        if cfg.get("model") == model_key and not cfg.get("adapter") and not cfg.get("subset") and not cfg.get("iv"):
            if (OUT / d.name / "hb_train.jsonl").exists():
                best = d.name
    return best


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def jdump(obj):
    return json.dumps(obj, sort_keys=True, default=str)
