"""Run the kit's LoRA trainer (code/train_lora.py, unmodified) on an add-on data file. Only its read of
gsm8k_train2000.jsonl (-> --data) and RUNS (-> pilot/addons/runs) are redirected; every hyperparameter is copied from
the kit's plain run --mirror (default <model>_lora_s0), with the penalty off. Writes pilot/addons/runs/<run-id>/.
Usage: python -I code/addons/train_addon.py --model q05 --run-id q05_against_s0 --data ROWS.jsonl [--micro-bs 2]
"""
import argparse
import gc
import inspect
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this file's folder (code/addons)
from acommon import ADD_RUNS, PROJECT, RUNS, file_sha, log, read_json, read_jsonl, write_json  # noqa: E402

COPY = ["n_train", "bs", "micro_bs", "lr", "rank", "alpha", "dropout", "warmup", "max_len", "n_ckpt", "seed", "dtype",
        "monitor_every", "base_run", "quiet_k", "anchor_bs_rule", "anchor_bs_ref"]


def _mps():
    import torch
    return torch.backends.mps.is_available()


def mem_str():
    """MPS live (tensors) and driver (everything the process holds on the GPU) memory, GiB."""
    if not _mps():
        return "cpu (no MPS)"
    import torch
    g = 2 ** 30
    return f"live {torch.mps.current_allocated_memory() / g:.2f} / driver {torch.mps.driver_allocated_memory() / g:.2f} GiB"


def free_cached():
    gc.collect()
    if _mps():
        import torch
        torch.mps.empty_cache()


def recent_steps(log_path, n=10):
    """Largest forward peak, driver memory and step time over the last n step records the kit
    has flushed to train_log.jsonl (it flushes every 10th step, just before the monitor)."""
    try:
        rs = [json.loads(l) for l in open(log_path) if '"sec"' in l]
    except Exception:
        return ""
    rs = rs[-n:]
    if not rs:
        return ""
    pk = max(rs, key=lambda r: r.get("peak_fwd_gb", 0))
    return (f"; steps {rs[0]['step']}-{rs[-1]['step']}: max fwd peak {pk.get('peak_fwd_gb')} GB (step {pk['step']}, "
            f"T {pk.get('T')}), max driver {max(r.get('drv_gb', 0) for r in rs)} GB, max {max(r['sec'] for r in rs)} s/step")


def install_monitor_memlog(train_lora, log_path):
    """Wrap the kit's drift monitor: free cached memory before and after it and log memory.
    The wrapped call and its returned record are unchanged."""
    orig = train_lora.Anchors.monitor

    def monitor(self, model, heads=None):
        free_cached()
        before = mem_str()
        rec = orig(self, model, heads)
        free_cached()
        log(f"[mem] monitor: {before} before, {mem_str()} after{recent_steps(log_path)}")
        return rec

    train_lora.Anchors.monitor = monitor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q05")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mirror", default=None, help="kit plain run id to copy hyperparameters from")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke tests only")
    ap.add_argument("--mirror-config", default=None, help="a config.json to copy instead of the --mirror run's")
    ap.add_argument("--micro-bs", type=int, default=0,
                    help="override the mirrored micro-batch size (memory only; effective batch and loss unchanged)")
    # --seed changes only the seed, which the kit gives to torch, random and numpy (LoRA init, dropout masks and the
    # trainer's row shuffle); data, hyperparameters and steps stay the mirrored run's.
    ap.add_argument("--seed", type=int, default=None, help="override the mirrored seed (run id must end in _s<seed>)")
    args = ap.parse_args()
    if args.seed is not None and not args.run_id.endswith(f"_s{args.seed}"):
        raise SystemExit(f"--seed {args.seed} needs a run id ending in _s{args.seed} (got {args.run_id})")
    data = Path(args.data)
    if not data.is_absolute():
        data = PROJECT / data
    rows = read_jsonl(data)
    assert all({"id", "user", "answer"} <= set(r) for r in rows), "rows need id, user, answer"

    import train_lora
    src = inspect.getsource(train_lora.main)
    if 'read_jsonl(PREP / "gsm8k_train2000.jsonl")' not in src or "RUNS / args.run_id" not in src:
        raise SystemExit("train_lora.main no longer reads gsm8k_train2000.jsonl / RUNS as expected; "
                         "update train_addon.py before running")
    mirror = args.mirror or f"{args.model}_lora_s0"
    mcfg = read_json(args.mirror_config or (RUNS / mirror / "config.json"))
    if mcfg.get("model") != args.model:
        raise SystemExit(f"mirror run {mirror} is for model {mcfg.get('model')}")
    if float(mcfg.get("lam_rule", 0) or 0) or float(mcfg.get("lam_ref", 0) or 0):
        raise SystemExit(f"mirror run {mirror} is not a plain run")

    redirected = {"n": 0}
    orig = train_lora.read_jsonl

    def read_jsonl_swapped(path):
        if Path(path).name == "gsm8k_train2000.jsonl":
            redirected["n"] += 1
            return orig(data)
        return orig(path)

    train_lora.read_jsonl = read_jsonl_swapped
    train_lora.RUNS = ADD_RUNS
    micro = mcfg.get("micro_bs")
    if args.micro_bs:
        bs = int(mcfg.get("bs") or 8)
        if not (1 <= args.micro_bs <= bs and bs % args.micro_bs == 0):
            raise SystemExit(f"--micro-bs {args.micro_bs} must divide the batch size {bs}")
        micro = args.micro_bs
    argv = ["train_lora.py", "--model", args.model, "--run-id", args.run_id, "--lam", "0"]
    for k in COPY:
        v = micro if k == "micro_bs" else mcfg.get(k)
        if k == "seed" and args.seed is not None:
            v = args.seed
        if v is None:
            continue
        argv += ["--" + k.replace("_", "-"), str(v)]
    if args.max_steps:
        argv += ["--max-steps", str(args.max_steps)]
    rd = ADD_RUNS / args.run_id
    rd.mkdir(parents=True, exist_ok=True)
    write_json(rd / "addon_data.json", {
        "label": "M", "data_file": str(data), "data_sha256_16": file_sha(data), "n_rows": len(rows),
        "mirrored_kit_run": mirror, "mirrored_config_hash": mcfg.get("config_hash"),
        "micro_bs": micro, "micro_bs_mirrored": mcfg.get("micro_bs"),
        "micro_bs_note": ("memory only: same effective batch, data order, seed, LR schedule, loss and checkpoints; "
                          "LoRA dropout masks are drawn per micro-batch") if micro != mcfg.get("micro_bs") else None,
        "argv": argv[1:], "how": "kit train_lora.main() with read_jsonl(gsm8k_train2000) and RUNS redirected",
        **({"seed": args.seed, "seed_mirrored": mcfg.get("seed"),
            "seed_note": "only the seed differs from the mirrored run: LoRA init, dropout masks, row shuffle"}
           if args.seed is not None else {})})
    install_monitor_memlog(train_lora, rd / "train_log.jsonl")
    log(f"training {args.run_id} on {data.name} ({len(rows)} rows) with the hyperparameters of {mirror}"
        + (f", micro-batch {micro} (mirrored run: {mcfg.get('micro_bs')})" if micro != mcfg.get("micro_bs") else ""))
    log(f"[mem] start: {mem_str()}")
    sys.argv = argv
    try:
        train_lora.main()
    except BaseException:
        log(f"[mem] at failure: {mem_str()}{recent_steps(rd / 'train_log.jsonl', 5)}")
        raise
    if redirected["n"] != 1:
        raise SystemExit(f"data redirect fired {redirected['n']} times (expected 1): run is invalid")
    ids = read_json(rd / "train_ids.json")
    want = {r["id"] for r in rows}
    if not ids or any(i not in want for i in ids):
        raise SystemExit("train_ids.json does not match the add-on data: run is invalid")
    log(f"verified: {len(ids)} training examples, all from {data.name}")


if __name__ == "__main__":
    main()
