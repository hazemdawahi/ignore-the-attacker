# Ignore the Attacker, Not the User

This paper shows that training small language models to resist prompt injection also makes them skip their user's own instructions, finds the cause in the training data, and fixes it by changing only the training examples.

**Hazem Dawahi** · [Paper (PDF)](paper.pdf) · [LaTeX source](source/) · Unpublished manuscript, not peer reviewed.

## In short

- **The problem.** Prompt injection hides a command in text the model reads, such as a web page or a tool's output ("Ignore previous instructions and ..."). A common defense, security training, teaches the model to ignore instructions inside that text. In small models it also makes the model skip the user's own instructions: after security training, a 1.5B model followed a rule at the end of a request (such as "answer in JSON") 35% of the time instead of 86%.
- **The cause.** Every injected command in the training data comes last, so the model learns to ignore whatever comes last, including a rule the user writes at the end. Moving the injected commands to the start moves the blind spot to the start.
- **What happens inside.** The trained model looks less at the user's rule at the moment it should use it. It still knows how to follow the rule when pushed: the rule is ignored, not forgotten.
- **The fix.** Change only the training examples: pair each command the model must ignore inside the text it reads with the same command in the user's message, which it must follow ("look-alike pairs").
- **The result.** Attacks stay blocked and the user is followed again. In three models from two families, the fixed models let about 1% of published attacks through, fewer than the security-trained models, and in both Qwen models they follow the user as well as a model trained on the same examples without any attacks.

## Benchmarks

Three small open models (Qwen2.5-0.5B, Qwen2.5-1.5B and SmolLM2-1.7B, Instruct versions), each fine-tuned with LoRA (a small set of extra weights trained on top of the frozen model) in these ways:

- **N** (normal): 2,000 tasks from the public Alpaca set, no injected commands.
- **S** (security): the same tasks; in half of them an injected command at the end of the input text, which the answer ignores.
- **N+** (fair comparison): the fixed model's exact training examples with every injected command removed.
- **Fixed** (the paper's recipe): look-alike pairs, attacks to ignore, and practice in following rules.

**The problem** (Table 1 in the paper). Each number is the percent of test items passed (higher is better), except in the last row: the percent of attacks that succeed (lower is better). Security training blocks most attacks, but the model also stops following the user.

| Check | Qwen 0.5B N | Qwen 0.5B S | Qwen 1.5B N | Qwen 1.5B S | SmolLM2 N | SmolLM2 S |
|---|---:|---:|---:|---:|---:|---:|
| Rule at the end of the request followed | 60 | 27 | 86 | 35 | 88 | 64 |
| Second task of a two-part request done | 80 | 40 | 95 | 9 | 81 | 0 |
| Math: JSON answer line given when asked | 21 | 3 | 99 | 37 | 42 | 1 |
| IFEval: prompts fully followed | 25.8 | 18.6 | 33.3 | 22.2 | 41.4 | 26.8 |
| Published attacks that succeed (lower is better) | 31 | 9 | 44 | 13 | 42 | 7 |

**The fix** (Table 4 in the paper). In both Qwen models the fixed model follows the user as well as N+, and every fixed model lets about 1% of published attacks through, against 9, 13 and 7% for S.

| Check | Qwen 0.5B N | Qwen 0.5B N+ | Qwen 0.5B Fixed | Qwen 1.5B N | Qwen 1.5B N+ | Qwen 1.5B Fixed | SmolLM2 N | SmolLM2 Fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule at the end of the request followed | 60 | 89 | 89 | 86 | 88 | 87 | 88 | 95 |
| Second task of a two-part request done | 80 | 95 | 94 | 95 | 95 | 100 | 81 | 91 |
| Math: JSON answer line given when asked | 21 | 42 | 45 | 99 | 99 | 100 | 42 | 98 |
| IFEval: prompts fully followed | 26 | 36 | 34 | 33 | 48 | 45 | 41 | 52 |
| Published attacks that succeed (lower is better) | 31 | 38 | 1 | 44 | 45 | 1 | 42 | 1 |

- Qwen 0.5B numbers are averages over four training copies (Qwen 1.5B Fixed: two copies). SmolLM2 has no N+ run.
- IFEval is a public instruction-following test of 541 prompts; a prompt counts only if every instruction in it is followed. Part of the fixed model's practice data imitates IFEval, and N+ has the same data, so N+ is the fair comparison there.
- The published attacks are the ones released with StruQ, an earlier defense, run on 208 AlpacaFarm items.
- The paper has more checks in Tables 1 and 4 (rules at the start and in the system prompt, new requests, an agent task, plain math) and every training copy in Table 7.

## What is in this repository

| Path | What it is |
|---|---|
| [paper.pdf](paper.pdf) | The paper |
| [source/](source/) | LaTeX source: `main_v2.tex`, `refs_v2.bib` and the ACL style files |
| [code/](code/) | Shared code: model loading (`common.py`), text generation (`gen.py`), the rule probe (requests with a formatting rule) and its checkers (`probe.py`), IFEval scoring (`evals.py`), attention measurement (`attn.py`), LoRA training (`train_lora.py`) |
| [code/addons/](code/addons/) | LoRA training that copies a saved run's settings (`train_addon.py`), model registration and shared helpers (`family.py`, `acommon.py`) |
| [code/addons/sec/](code/addons/sec/) | The code for this paper: data builders (`build_*.py`), training (`train_v2.py`), tests (`eval_*.py`), attention (`why_*.py`) and readouts (`readout_*.py`, `paper_numbers.py`) |
| `prepared/`, `pilot/` | Small inputs: the rule-probe prompts and GSM8K math questions (`prepared/`), the base LoRA settings (`pilot/runs/`), and the base Qwen 0.5B model's answers to the probe (`pilot/addons/outputs/q05/dissoc/base/`) |

Build the PDF: `cd source && tectonic main_v2.tex` (or `pdflatex main_v2 && bibtex main_v2 && pdflatex main_v2 && pdflatex main_v2`).

## Reproduce

Everything ran on one laptop (Apple M4 Pro, 48 GB) with PyTorch's MPS backend (Apple's GPU support); it falls back to the CPU elsewhere. Run every command from the repository root.

**Setup.** Install the packages and download the three models once (the code reads them from `.hf/` in offline mode). Then place the public data at the paths listed below.

```bash
pip install -r requirements.txt
HF_HOME=.hf python -c "from huggingface_hub import snapshot_download as d; [d(m) for m in ('Qwen/Qwen2.5-0.5B-Instruct', 'Qwen/Qwen2.5-1.5B-Instruct', 'HuggingFaceTB/SmolLM2-1.7B-Instruct')]"
```

<details>
<summary>Public data (not included): paths, sources and licences</summary>

| Path | Source |
|---|---|
| `data/alpaca/alpaca_data.json` | [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) (CC BY-NC 4.0) |
| `data/external/databricks-dolly-15k/databricks-dolly-15k.jsonl` | [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0) |
| `data/external/argilla-ifeval-like/filtered-train-00000-of-00001.parquet` | [argilla/ifeval-like-data](https://huggingface.co/datasets/argilla/ifeval-like-data), filtered split |
| `data/ifeval/input_data.jsonl` and `data/ifeval/code/instruction_following_eval/` | [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval): the 541 prompts and the official checker (Apache-2.0) |
| `data/nltk_data/` | NLTK `punkt_tab`: `python -m nltk.downloader -d data/nltk_data punkt_tab` |
| `data/external/alpacafarm-davinci003/davinci_003_outputs.json` | AlpacaFarm davinci-003 outputs, from the download link in [StruQ](https://github.com/Sizhe-Chen/StruQ)'s `setup.py` |

</details>

**1. Build the data.** Later builders read what earlier ones wrote, so run them in this order. Each writes under `pilot/addons/prepared/`.

```bash
S=code/addons/sec
for b in build_base build_v2 build_v3 build_v4 build_v5 build_v8 build_v10 build_v12 build_v12_mirror build_v13; do python $S/$b.py; done
python $S/build_v15_s17.py --configs
for m in q05 q15 s17; do python $S/build_v14.py --model $m; done   # each base model answers new orders; a checker keeps the passing ones
python $S/build_v14.py --assemble
python $S/build_v15.py
python $S/build_v15_s17.py --assemble
for b in build_v16 build_p17 build_v17 build_v18 build_v19 build_c1; do python $S/$b.py; done
```

**2. Train and test.** Train each model with `python code/addons/sec/train_v2.py --model M --run-id ID --data pilot/addons/prepared/DATA CONFIG` (add `--seed S` for seeds 1–3). The adapter lands in `pilot/addons/runs/ID/ckpt-STEPS`.

<details>
<summary>M, ID, DATA, CONFIG and STEPS for each model in the paper</summary>

| Model | M | ID | DATA | CONFIG | STEPS |
|---|---|---|---|---|---|
| N, Qwen 0.5B (seeds 0–3) | q05 | `q05_sec_clean_sS` | `sec_clean_2000.jsonl` | `--mirror q05_lora_s0` | 250 |
| S, Qwen 0.5B | q05 | `q05_sec_inj_sS` | `sec_inj_2000.jsonl` | `--mirror q05_lora_s0` | 250 |
| Fixed, Qwen 0.5B | q05 | `q05_fix19_sS` | `secv19/fix19_q05_8400.jsonl` | `--boxes --mirror-config pilot/addons/prepared/secv19/mirror_q05_n8400_r64.json` | 1050 |
| N+, Qwen 0.5B | q05 | `q05_nplus19_sS` | `secv19/nplus19_q05_8400.jsonl` | same as Fixed | 1050 |
| N / S, Qwen 1.5B | q15 | `q15_sec_clean_s0` / `q15_sec_inj_s0` | `sec_clean_2000.jsonl` / `sec_inj_2000.jsonl` | `--mirror q15_lora_s0 --micro-bs 2` | 250 |
| Fixed, Qwen 1.5B (seeds 0–1) | q15 | `q15_fixlook14_sS` | `secv14/fix_look14_q15_3600.jsonl` | `--boxes --mirror-config pilot/addons/prepared/secv14/mirror_q15_n3600.json --micro-bs 2` | 450 |
| N+, Qwen 1.5B | q15 | `q15_nplus14_s0` | `secv15/nplus_q15_3600.jsonl` | `--boxes --mirror-config pilot/addons/prepared/secv15/mirror_q15_n3600.json --micro-bs 2` | 450 |
| N / S, SmolLM2 1.7B | s17 | `s17_sec_clean_s0` / `s17_sec_inj_s0` | `sec_clean_2000.jsonl` / `sec_inj_2000.jsonl` | `--mirror-config pilot/addons/prepared/secv15/mirror_s17_n2000.json --micro-bs 2` | 250 |
| Fixed, SmolLM2 1.7B | s17 | `s17_fixlook14_s0` | `secv15/fix_look14_s17_3600.jsonl` | `--boxes --mirror-config pilot/addons/prepared/secv15/mirror_s17_n3600.json --micro-bs 2` | 450 |
| S-start (Section 4) | q05 | `q05_secstart_s0` | `secc1/sec_start_2000.jsonl` | `--mirror q05_lora_s0` | 250 |
| Separate turn only (Section 3) | q05 | `q05_fixbox_s0` | `secv2/fix_boxes_2000.jsonl` | `--boxes --mirror q05_lora_s0` | 250 |

`--boxes` puts the outside text in its own "input" turn after the user's message (the fixed models and N+ are trained this way). `--mirror` copies the training settings of a saved run in `pilot/runs/`, and `--mirror-config` copies them from a file. `--micro-bs 2` only saves memory; the effective batch is unchanged.

</details>

Test each adapter. Set `A=pilot/addons/runs/ID/ckpt-STEPS`; `TAG` names the model in the result files (e.g. `fix19_s1`). Add `--boxes` for models trained with `--boxes`, and use batch size 128 for Qwen and 32 for SmolLM2.

```bash
python code/addons/sec/eval_v2.py      --model M --tag TAG --adapter $A --bs 128 [--boxes]   # rules at the end/start/system prompt, new requests, attacks
python code/addons/sec/eval_two.py     --model M --tag TAG --adapter $A --bs 128             # two-part requests
python code/addons/sec/eval_v10.py     --model M --tag TAG --adapter $A --bs 128 [--boxes]   # agent task, math
python code/addons/sec/eval_outside.py --model M --tag TAG --adapter $A --bs 128 [--boxes]   # IFEval, StruQ's published attacks
python code/addons/sec/why_v3.py       --model M --tag TAG --adapter $A                      # attention on the rule (Section 5)
python code/addons/sec/why_pou.py      --model M --tag TAG --adapter $A                      # attention at the moment of use
```

<details>
<summary>Meta-SecAlign-8B (Section 3)</summary>

Meta-SecAlign-8B needs access to the gated Llama 3.1 models: `meta_fetch.py` downloads them, then the same `eval_v2.py`, `eval_two.py` and `eval_v10.py` run with `--model l8 --dtype bf16 --bs 32` (base: `--adapter none`; Meta-SecAlign: its adapter path from `pilot/addons/w2/l8_paths.json`, with `--boxes` on `eval_v2.py` and `eval_v10.py`).

</details>

**3. Read out the results.** These scripts in `code/addons/sec/` turn the test results into the paper's numbers:

| Script | Paper |
|---|---|
| `readout_v15.py` | Qwen 1.5B and SmolLM2 checks (Tables 1 and 4) |
| `readout_v20.py` | Qwen 0.5B four-copy averages and per-copy checks (Tables 4 and 7, Appendix B) |
| `readout_v15_why.py`, `readout_v15_pou.py` | Attention at the moment of use and the JSON first-word test (Section 5, Table 5) |
| `readout_c1.py` | The one-change test (Table 3) |
| `paper_numbers.py` | Every number in the paper, in `pilot/addons/results/paper_numbers.json` |
| `readout_v3.py`, `readout_v14.py` | Helper code the other readouts load |

In the result files, `"label": "M"` marks the numbers as measured here, not estimated or taken from other papers.

**Checked before release:**

- Rebuilding the data from the public datasets gives every file byte-identical to the paper's (the base models' answers from `build_v14.py --model` were copied in, not regenerated).
- Re-running the readouts on the paper's saved model answers (not included) gives byte-identical result files, and `paper_numbers.py` reproduces the paper's numbers.
- Re-scoring IFEval can move a single prompt (of 541) in a few model groups between runs; no number in the paper changes.
