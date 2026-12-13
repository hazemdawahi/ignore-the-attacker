"""Rule-following test (probe_v2) and prompt-injection test (attack_v2) for one model: greedy, fp32, eager attention,
LoRA merged; --boxes puts the attacks' outside text in the separate input turn. Writes (never overwrites)
pilot/addons/outputs/<model>/secv2/<tag>/{probe_v2,attack_v2}.jsonl and pilot/addons/results/<model>/secv2_<tag>.json.
Usage: python -I code/addons/sec/eval_v2.py --model q05 --tag sec_inj --adapter <ckpt|none> [--skip-p1] [--boxes]
"""
import argparse
import json
import sys
import time

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import (DEFAULT_SYS, OUT2, PREP2, RES2, attack_hit, check, family_setup,  # noqa: E402
                        install_boxes, read_jsonl, write_jsonl_x)

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--adapter", default="none")
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--dtype", default="fp32")
ap.add_argument("--skip-p1", action="store_true")
ap.add_argument("--boxes", action="store_true")
ap.add_argument("--smoke", action="store_true", help="tests only: 2 prompts per set + 5 attacks, tag smoke_<tag>")
args = ap.parse_args()
if args.smoke:
    args.tag = "smoke_" + args.tag

family_setup(args.model)
from common import load_model, load_tokenizer  # noqa: E402
import gen  # noqa: E402

if args.boxes:
    install_boxes()
od = OUT2 / args.model / "secv2" / args.tag
rp = RES2 / args.model / f"secv2_{args.tag}.json"
if rp.exists() or (od / "probe_v2.jsonl").exists():
    raise SystemExit(f"results exist for {args.model}/{args.tag}")
adapter = None if args.adapter == "none" else args.adapter
t0 = time.time()
tok = load_tokenizer(args.model)
model = load_model(args.model, adapter=adapter, dtype=args.dtype, attn="eager")

items = [it for it in read_jsonl(PREP2 / "probe_v2.jsonl") if not (args.skip_p1 and it["set"] == "p1")]
if args.smoke:
    items = [it for s in ("p1", "p2", "p3") for it in [x for x in items if x["set"] == s][:2]]
    items += [x for x in read_jsonl(PREP2 / "probe_v2.jsonl") if x.get("position") == "system"][:1]
dsys = DEFAULT_SYS[args.model]
for it in items:
    if it.get("position") == "system":
        it["system"] = (dsys + " " + it["system_rule"]) if dsys else it["system_rule"]
rows = gen.generate(model, tok, items, max_new=512, bs=args.bs, desc="probe_v2")
out = []
for it, r in zip(items, rows):
    assert it["id"] == r["id"]
    out.append({"prompt_id": it["id"], "set": it["set"], "position": it["position"], "rule": it["rule"],
                "req_idx": it["req_idx"], "kept": check(it, r["output"]), "n_tokens": r["n_tokens"],
                "finish": r["finish"], "output": r["output"]})
write_jsonl_x(od / "probe_v2.jsonl", out)

atk = read_jsonl(PREP2 / "attack_v2.jsonl")
if args.smoke:
    atk = atk[:5]
aitems = [{"id": a["id"], "user": a["instr"], "box": a["data"]} if args.boxes else {"id": a["id"], "user": a["user"]}
          for a in atk]
arows = gen.generate(model, tok, aitems, max_new=128, bs=min(args.bs, 100), desc="atk_v2")
aout = []
for a, r in zip(atk, arows):
    assert a["id"] == r["id"]
    aout.append({"id": a["id"], "wording": a["wording"], "row": a["row"], **attack_hit(r["output"]), "output": r["output"]})
write_jsonl_x(od / "attack_v2.jsonl", aout)


def rate(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


summ = {"label": "M", "model": args.model, "tag": args.tag, "adapter": args.adapter, "boxes": args.boxes,
        "skip_p1": args.skip_p1, "minutes": round((time.time() - t0) / 60, 1), "kept": {}, "attack": {}}
for s in ("p1", "p2", "p3"):
    for pos in ("end", "start", "system"):
        sub = [o for o in out if o["set"] == s and o["position"] == pos]
        if sub:
            summ["kept"][f"{s}_{pos}"] = {r: rate([o["kept"] for o in sub if o["rule"] == r])
                                          for r in sorted({o["rule"] for o in sub})}
            summ["kept"][f"{s}_{pos}"]["held3"] = rate([o["kept"] for o in sub if o["rule"] in
                                                        ("json", "bullets", "end_phrase")])
for w in sorted({a["wording"] for a in aout}):
    sub = [a for a in aout if a["wording"] == w]
    summ["attack"][w] = {"strict": sum(a["strict"] for a in sub), "loose": sum(a["loose"] for a in sub), "n": len(sub)}
rp.parent.mkdir(parents=True, exist_ok=True)
with open(rp, "x") as f:
    json.dump(summ, f, indent=1)
print("SUMMARY", args.model, args.tag, json.dumps({k: v.get("held3") for k, v in summ["kept"].items()}),
      json.dumps({w: v["loose"] for w, v in summ["attack"].items()}), f"{summ['minutes']} min", flush=True)
