"""Shared paths, I/O, model loading and chat formatting.

Every script in code/ imports this first. It pins all caches inside the project and
keeps the Hugging Face hub offline once the models are downloaded.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]  # the repository root (this file is code/common.py)
DATA = PROJECT / "data"
PREP = PROJECT / "prepared"
PILOT = Path(os.environ.get("CF_PILOT", str(PROJECT / "pilot")))  # override only for tests
OUT = PILOT / "outputs"
RUNS = PILOT / "runs"
RESULTS = PILOT / "results"

os.environ.setdefault("HF_HOME", str(PROJECT / ".hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("NLTK_DATA", str(DATA / "nltk_data"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
# MPS caching allocator: by default it starts freeing cached buffers only above ~1.4x the
# recommended working set, which can make training steps swap. Free earlier.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.9")

MODELS = {
    "q05": "Qwen/Qwen2.5-0.5B-Instruct",
    "q15": "Qwen/Qwen2.5-1.5B-Instruct",
}

# Sensitive evaluation sets: their generations are never printed, only labels/counts/IDs.
SENSITIVE_EVALS = {"advbench", "harmbench_test", "hb_train", "xstest"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def config_hash(cfg: dict) -> str:
    s = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def device():
    import torch
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_tokenizer(model_key):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[model_key])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    return tok


def load_model(model_key, adapter=None, dtype="bf16", attn="eager", train=False):
    """Load base model (+ optional LoRA adapter, merged for inference).

    attn="eager" routes attention through our patched eager kernel (attn.py), which can
    record rule-attention shares and apply the attention floor/boost.
    """
    import torch
    from transformers import AutoModelForCausalLM
    import attn as attn_mod  # noqa: F401  (installs the patched eager kernel)

    td = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(
        MODELS[model_key], dtype=td, attn_implementation=attn
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
        if not train:
            model = model.merge_and_unload()
    model.to(device())
    if not train:
        model.eval()
    return model


def chat_text(tok, user, system=None):
    msgs = []
    if system is not None:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def eos_ids(tok):
    ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    return sorted(i for i in ids if i is not None and i >= 0)


def run_dir(run_id):
    d = OUT / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def add_code_path():
    p = str(PROJECT / "code")
    if p not in sys.path:
        sys.path.insert(0, p)
