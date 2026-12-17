"""Optional download of tokenizer and network configuration, never weights."""
from pathlib import Path
from urllib.request import urlopen
import sys

ROOT = Path(__file__).resolve().parent
REPOS = {"sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
         "sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5"}


def prepare(kind):
    repo = REPOS[kind]
    files = ["scheduler/scheduler_config.json", "unet/config.json", "vae/config.json"]
    for suffix in (["", "_2"] if kind == "sdxl" else [""]):
        files.append(f"text_encoder{suffix}/config.json")
        files.extend(f"tokenizer{suffix}/{name}" for name in
                     ("merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json"))
    for name in files + ["model_index.json"]:
        path = ROOT / "local" / kind / name
        if path.exists() and path.stat().st_size:
            continue
        print(kind, name, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(f"https://huggingface.co/{repo}/resolve/main/{name}", timeout=60) as r:
            data = r.read()
        if name.endswith(".json"):
            import json
            json.loads(data)
        path.write_bytes(data)


if __name__ == "__main__":
    prepare(sys.argv[1] if len(sys.argv) > 1 else "sdxl")
