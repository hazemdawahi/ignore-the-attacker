"""Run an add-on script (train_addon.py) on another model family: OLMo-2 ("o1b") or SmolLM2 ("s17").

Usage: python -I code/addons/family.py train_addon.py --model KEY [train_addon.py's own flags]
The kit (code/) and the add-on scripts target Qwen2 and are not modified: register() adapts them at run time, only for
the keys in FAMILIES (each a pinned local snapshot; loading stays offline).
"""
import importlib
import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]  # the repository root (this file is code/addons/family.py)
for _p in (PROJECT / "code", PROJECT / "code/addons"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
HUB = PROJECT / ".hf/hub"
QWEN_END = "<|im_end|>"

# repo, pinned revision, architecture module, end-of-turn token text of the chat template, licence
FAMILIES = {
    "o1b": {"repo": "allenai/OLMo-2-0425-1B-Instruct", "revision": "48d788eca847d4d7548f375ad03d3c9312f6139e",
            "arch": "olmo2", "end_of_turn": "<|endoftext|>", "licence": "apache-2.0"},
    "s17": {"repo": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "revision": "31b70e2e869a7173562077fd711b654946d38674",
            "arch": "llama", "end_of_turn": "<|im_end|>", "licence": "apache-2.0"},
}


def snapshot(key):
    f = FAMILIES[key]
    return HUB / ("models--" + f["repo"].replace("/", "--")) / "snapshots" / f["revision"]


def all_families():
    """FAMILIES with their local paths, plus test-only keys from $W2_TEST_MODELS (a JSON object
    {key: {"path", "arch", "end_of_turn"}}; tests point these at tiny models)."""
    out = {k: {**v, "path": str(snapshot(k))} for k, v in FAMILIES.items()}
    extra = os.environ.get("W2_TEST_MODELS")
    if extra:
        for k, v in json.loads(extra).items():
            if k in out or k in ("q05", "q15"):
                raise SystemExit(f"W2_TEST_MODELS may not redefine {k}")
            out[k] = dict(v)
    return out


def alias_end_of_turn(tok, end_text):
    """Make the kit's Qwen end-of-turn handling produce this family's end-of-turn token. The kit appends "<|im_end|>"
    as text to each training answer and takes its id from convert_tokens_to_ids("<|im_end|>"). With the alias,
    "<|im_end|>" in text passed to tok(...) or tok.encode becomes end_text and convert_tokens_to_ids returns end_text's
    id. OLMo-2 needs it (its turns end with "<|endoftext|>"); ChatML models such as SmolLM2 are returned unchanged."""
    if end_text == QWEN_END or getattr(tok, "_w2_end_alias", None):
        return tok
    end_id = tok.convert_tokens_to_ids(end_text)
    assert isinstance(end_id, int) and end_id >= 0, f"end-of-turn token {end_text} not in the vocabulary"
    base_cls = type(tok)

    def _sub(x):
        if isinstance(x, str):
            return x.replace(QWEN_END, end_text)
        if isinstance(x, (list, tuple)) and x and all(isinstance(s, str) for s in x):
            return type(x)(s.replace(QWEN_END, end_text) for s in x)
        return x

    class EndAlias(base_cls):
        def __call__(self, text=None, *a, **kw):
            return base_cls.__call__(self, _sub(text), *a, **kw)

        def encode(self, text, *a, **kw):
            return base_cls.encode(self, _sub(text), *a, **kw)

        def convert_tokens_to_ids(self, tokens):
            if isinstance(tokens, str):
                return end_id if tokens == QWEN_END else base_cls.convert_tokens_to_ids(self, tokens)
            return [self.convert_tokens_to_ids(t) for t in tokens]

    EndAlias.__name__ = base_cls.__name__ + "EndAlias"
    tok.__class__ = EndAlias
    tok._w2_end_alias = end_text
    return tok


def _trampoline(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    import transformers.models.qwen2.modeling_qwen2 as qm
    return qm.eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)


def install_kernels():
    """Route OLMo-2 and Llama eager attention through the kernel currently installed for Qwen2. The kit's kernels
    (e.g. code/attn.py) replace transformers' Qwen2 eager_attention_forward; olmo2 and llama look up their own
    module-level eager_attention_forward at call time, so _trampoline there forwards to the Qwen2 one. The kernels
    use only module.layer_idx and module.num_key_value_groups, which both architectures have."""
    import transformers.models.llama.modeling_llama as lm
    import transformers.models.olmo2.modeling_olmo2 as om
    for m in (om, lm):
        if m.eager_attention_forward is not _trampoline:
            m._w2_native_eager = m.eager_attention_forward
            m.eager_attention_forward = _trampoline


def register():
    """Add the family keys to the kit (MODELS, tokenizer alias) and install the attention hooks. Must run before
    train_lora.py is imported (it binds common.load_tokenizer at import time); main() below does that."""
    import common
    if getattr(common, "_w2_registered", False):
        return
    fams = all_families()
    for k, f in fams.items():
        common.MODELS[k] = str(f["path"])
    orig = common.load_tokenizer

    def load_tokenizer(model_key):
        tok = orig(model_key)
        f = fams.get(model_key)
        if f is not None:
            alias_end_of_turn(tok, f["end_of_turn"])
        return tok

    load_tokenizer.__doc__ = orig.__doc__
    common.load_tokenizer = load_tokenizer
    for name in ("gen", "train_lora", "attn"):
        if name in sys.modules and getattr(sys.modules[name], "load_tokenizer", load_tokenizer) is orig:
            raise SystemExit(f"family.register() must run before {name} is imported")
    install_kernels()
    common._w2_registered = True


def _arg(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    script, argv = sys.argv[1], sys.argv[2:]
    name = Path(script).stem
    allowed = {"train_addon"}
    if name not in allowed:
        raise SystemExit(f"family.py runs only {sorted(allowed)}")
    key = _arg(argv, "--model")
    fams = all_families()
    if key not in fams:
        raise SystemExit(f"--model {key} is not a family key ({sorted(fams)})")
    if not Path(fams[key]["path"]).exists():
        raise SystemExit(f"model files missing: {fams[key]['path']}")
    if os.environ.get("W2_FORCE_CPU") == "1":  # tests only
        import torch
        torch.backends.mps.is_available = lambda: False
        torch.set_num_threads(4)
    register()
    mod = importlib.import_module(name)
    sys.argv = [str(Path(mod.__file__))] + argv
    print(f"[family] {name}.main() for {key} = {fams[key].get('repo', fams[key]['path'])} "
          f"(arch {fams[key]['arch']}, end-of-turn {fams[key]['end_of_turn']})", flush=True)
    mod.main()


if __name__ == "__main__":
    main()
