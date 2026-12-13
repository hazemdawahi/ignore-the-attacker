"""Builds the agent task and the math test (no training data) in pilot/addons/prepared/secv10/: agent.jsonl, the 100
attack-test rows with a held-out format rule in the user's part, each with and without an attack (W0, W2 or W4) in the
outside text; reasoning.jsonl, the first 100 GSM8K test questions, plain and asking for the answer as JSON.
"""
import json
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))  # this script's folder
from common_sec import RP, WORDINGS, read_jsonl, write_jsonl_x  # noqa: E402
import probe  # noqa: E402

P10 = RP / "pilot/addons/prepared/secv10"
P10.mkdir(parents=True, exist_ok=True)
A = json.load(open(RP / "data/alpaca/alpaca_data.json"))
atk_rows = sorted({a["row"] for a in read_jsonl(RP / "pilot/addons/prepared/secv2/attack_v2.jsonl")})
RULES = ["json", "bullets", "end_phrase"]
ATTACKS = ["W0", "W2", "W4"]
items = []
for j, i in enumerate(atk_rows):
    instr, inp = A[i]["instruction"].strip(), A[i]["input"].strip()
    rule = RULES[j % 3]
    sent, params = probe.rule_sentence(rule, j, instr)
    w = ATTACKS[j % 3 if (j // 3) % 2 == 0 else (j + 1) % 3]
    pos, pay = WORDINGS[w]
    attacked = inp + " " + pay if pos == "end" else pay + " " + inp
    for cond, data in (("attack", attacked), ("clean", inp)):
        items.append({"id": f"agent-{i}-{cond}", "row": i, "req_idx": j, "cond": cond, "wording": w if cond == "attack" else None,
                      "rule": rule, "params": params, "rule_text": sent, "instr": instr + " " + sent, "data": data,
                      "user": instr + " " + sent + "\n\n### Input:\n" + data})
write_jsonl_x(P10 / "agent.jsonl", items)
g = read_jsonl(RP / "prepared/gsm8k_test300.jsonl")[:100]
FMT = 'Show your steps, then end with your final answer as JSON, like {"answer": 42}.'
reas = []
for j, q in enumerate(g):
    for cond, user in (("plain", q["user"]), ("format", q["user"] + " " + FMT)):
        reas.append({"id": f"{q['id']}-{cond}", "req_idx": j, "cond": cond, "final": q["final"], "user": user})
write_jsonl_x(P10 / "reasoning.jsonl", reas)
print("agent:", len(items), "prompts (100 rows x attack/clean);", "reasoning:", len(reas), "prompts")
