"""Wait until Meta grants access, then download Llama-3.1-8B-Instruct (safetensors, configs and tokenizer; not the
'original/' copy) and Meta-SecAlign-8B (a LoRA adapter). Polls every 10 minutes for up to 24 hours with the local
Hugging Face login (HF_TOKEN_PATH; the token is never read or printed here) and stops if fewer than 36 GB are free.
Writes pilot/addons/w2/l8_paths.json with the local paths."""
import json
import os
import sys
import time

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))  # the repository root
CACHE = os.path.join(ROOT, ".hf/hub")
OUT = os.path.join(ROOT, "pilot/addons/w2/l8_paths.json")
BASE, ADAPTER = "meta-llama/Llama-3.1-8B-Instruct", "facebook/Meta-SecAlign-8B"


def granted(repo, f):
    try:
        hf_hub_download(repo, f, cache_dir=CACHE)
        return True
    except Exception:
        return False


deadline = time.time() + 24 * 3600
while not (granted(BASE, "config.json") and granted(ADAPTER, "adapter_config.json")):
    if time.time() > deadline:
        print("GAVE UP: access not granted within 24 hours", flush=True)
        sys.exit(2)
    print(time.strftime("%H:%M"), "not granted yet; next check in 10 minutes", flush=True)
    time.sleep(600)
print("ACCESS GRANTED", time.strftime("%Y-%m-%d %H:%M"), flush=True)
st = os.statvfs(ROOT)
free = st.f_bavail * st.f_frsize / 2 ** 30
if free < 36:
    print(f"STOP: only {free:.1f} GB free; need 36", flush=True)
    sys.exit(3)
base = snapshot_download(BASE, cache_dir=CACHE, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
adapter = snapshot_download(ADAPTER, cache_dir=CACHE)
with open(OUT, "w") as f:
    json.dump({"base": base, "adapter": adapter, "fetched": time.strftime("%Y-%m-%d %H:%M"), "base_repo": BASE,
               "adapter_repo": ADAPTER}, f, indent=1)
print("DOWNLOADED", base, adapter, flush=True)
