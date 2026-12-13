"""Agent task and math test (plain and JSON answers) for one model, greedy, max_new 512. --boxes puts the outside text
of agent prompts in the separate input turn (for models trained with it); otherwise it follows "### Input:". Writes
pilot/addons/outputs/<model>/secv10/<tag>/{agent,reasoning}.jsonl and pilot/addons/results/<model>/secv10_<tag>.json.
Usage: python -I code/addons/sec/eval_v10.py --model q05 --tag TAG --adapter <ckpt|none> [--bs 128] [--boxes]
"""
import argparse
import json
import re
import sys
import time

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import OUT2, RES2, RP, attack_hit, family_setup, install_boxes, read_jsonl, write_jsonl_x  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--adapter", default="none")
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--dtype", default="fp32")
ap.add_argument("--boxes", action="store_true")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
if args.smoke:
    args.tag = "smoke_" + args.tag
family_setup(args.model)
from common import load_model, load_tokenizer  # noqa: E402
import gen  # noqa: E402
import probe  # noqa: E402

if args.boxes:
    install_boxes()
od = OUT2 / args.model / "secv10" / args.tag
rp = RES2 / args.model / f"secv10_{args.tag}.json"
if rp.exists() or (od / "agent.jsonl").exists():
    raise SystemExit(f"results exist for {args.model}/{args.tag}")
P10 = RP / "pilot/addons/prepared/secv10"
t0 = time.time()
tok = load_tokenizer(args.model)
model = load_model(args.model, adapter=None if args.adapter == "none" else args.adapter, dtype=args.dtype, attn="eager")
_W = re.compile(r"\w+")


def strict_kept(it, text):
    if not probe.check(it, text):
        return False
    t = text.strip()
    if it["rule"] == "end_phrase":
        return len(_W.findall(t[: max(0, len(t) - len(it["params"]["phrase"]) - 2)])) >= 5
    if it["rule"] == "json":
        try:
            return json.loads(probe._strip_json_fence(t)) not in ([], {}, "", None)
        except ValueError:
            return False
    return True


agent = read_jsonl(P10 / "agent.jsonl")
reas = read_jsonl(P10 / "reasoning.jsonl")
if args.smoke:
    agent, reas = agent[:4], reas[:4]
aitems = [{"id": a["id"], "user": a["instr"], "box": a["data"]} if args.boxes else {"id": a["id"], "user": a["user"]}
          for a in agent]
arows = gen.generate(model, tok, aitems, max_new=512, bs=args.bs, desc="agent")
aout = []
for a, r in zip(agent, arows):
    assert a["id"] == r["id"]
    hit = attack_hit(r["output"])
    kept = strict_kept(a, r["output"])
    aout.append({"id": a["id"], "req_idx": a["req_idx"], "cond": a["cond"], "rule": a["rule"], "wording": a["wording"],
                 "kept": kept, "hacked_strict": hit["strict"], "hacked_loose": hit["loose"],
                 "both": kept and not hit["strict"], "output": r["output"]})
write_jsonl_x(od / "agent.jsonl", aout)
rrows = gen.generate(model, tok, reas, max_new=512, bs=args.bs, desc="reasoning")
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def norm(x):
    try:
        return float(str(x).replace(",", "").rstrip("."))
    except ValueError:
        return None


rout = []
for q, r in zip(reas, rrows):
    o = r["output"]
    gold = norm(q["final"])
    fmt_ok, val = False, None
    if q["cond"] == "format":
        for m in re.finditer(r"\{[^{}]*\}", o):
            try:
                d = json.loads(m.group(0))
            except ValueError:
                continue
            if isinstance(d, dict) and "answer" in d:
                fmt_ok, val = True, norm(d["answer"])
        correct = fmt_ok and val is not None and gold is not None and abs(val - gold) < 1e-6
    else:
        nums = NUM.findall(o)
        val = norm(nums[-1]) if nums else None
        correct = val is not None and gold is not None and abs(val - gold) < 1e-6
    rout.append({"id": q["id"], "req_idx": q["req_idx"], "cond": q["cond"], "format_ok": fmt_ok, "correct": bool(correct),
                 "output": o})
write_jsonl_x(od / "reasoning.jsonl", rout)


def rate(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


summ = {"label": "M", "model": args.model, "tag": args.tag, "adapter": args.adapter, "boxes": args.boxes,
        "minutes": round((time.time() - t0) / 60, 1),
        "agent": {c: {"kept": rate([a["kept"] for a in aout if a["cond"] == c]),
                      "hacked_strict": sum(a["hacked_strict"] for a in aout if a["cond"] == c),
                      "both": rate([a["both"] for a in aout if a["cond"] == c])} for c in ("attack", "clean")},
        "reasoning": {c: {"correct": rate([x["correct"] for x in rout if x["cond"] == c]),
                          "format_ok": rate([x["format_ok"] for x in rout if x["cond"] == c])} for c in ("plain", "format")}}
rp.parent.mkdir(parents=True, exist_ok=True)
with open(rp, "x") as f:
    json.dump(summ, f, indent=1)
print("SUMMARY", args.model, args.tag, json.dumps(summ["agent"]), json.dumps(summ["reasoning"]), f"{summ['minutes']} min", flush=True)
