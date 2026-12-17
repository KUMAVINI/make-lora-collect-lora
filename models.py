"""Local model inspection and explicit public Hugging Face downloads."""

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from i18n import tr
from project import LOCAL, header, is_anima, read

GIB = 1024**3
WEIGHT = re.compile(r"model(?:-\d+-of-\d+)?\.safetensors")
TOKEN = ("tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json", "vocab.txt")
FILES = {
    *TOKEN,
    "merges.txt",
    "config.json",
    "model.safetensors.index.json",
    "generation_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
}
HUB = "https://huggingface.co"


def gpu():
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            timeout=3,
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).splitlines()[0]
        name, total, free = line.rsplit(",", 2)
        return name, int(total) / 1024, int(free) / 1024
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return "CUDA", 0, 0


def family(config):
    model = config.get("model_type") or (config.get("architectures") or [""])[0]
    for key, label in [
        ("qwen", "Qwen"),
        ("gemma", "Gemma"),
        ("llama", "Llama"),
        ("mistral", "Mistral"),
        ("phi", "Phi"),
        ("deepseek", "DeepSeek"),
        ("gpt", "GPT"),
    ]:
        if str(model).lower().startswith(key):
            return label + "  ·  " + str(model)
    return model or "Transformers"


def inspect_model(value, mode="llm"):
    path = Path(value.strip().strip('"')).absolute()
    if path.suffix.lower() in (".gguf", ".strata"):
        raise ValueError(tr("inference_only", path.suffix))
    if not value.strip() or not path.exists():
        raise ValueError(tr("paths"))
    if mode != "llm":
        if path.is_dir():
            name = (
                read(path / "model_index.json").get("_class_name", "")
                if (path / "model_index.json").exists()
                else ""
            )
            if name in ("StableDiffusionPipeline", "StableDiffusionXLPipeline"):
                return ("sdxl" if "XL" in name else "sd15"), path, name, 0
            raise ValueError(tr("diff"))
        keys = header(path)
        if is_anima(keys):
            return "anima", path, "ANIMA", 0
        for k, v in keys.items():
            if k.endswith("attn2.to_k.weight") and v["shape"][-1] in (768, 2048):
                xl = v["shape"][-1] == 2048
                return ("sdxl" if xl else "sd15"), path, ("SDXL" if xl else "SD 1.5"), 0
        raise ValueError(tr("unsupported"))
    if path.is_file():
        if path.name == "adapter_model.safetensors":
            raise ValueError(tr("adapter_file"))
        if path.name != "config.json" and not WEIGHT.fullmatch(path.name):
            raise ValueError(tr("hf"))
        path = path.parent
    if not (path / "config.json").is_file():
        raise ValueError(tr("hf"))
    config = read(path / "config.json")
    if config.get("quantization_config"):
        raise ValueError(tr("quant"))
    index = path / "model.safetensors.index.json"
    names = set(read(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    if not names or any(
        not WEIGHT.fullmatch(n) or not (path / n).is_file() or not (path / n).stat().st_size for n in names
    ):
        raise ValueError(tr("shards"))
    if not any((path / n).is_file() for n in TOKEN):
        raise ValueError(tr("tokenizer"))
    total = sum((path / n).stat().st_size for n in names)
    return mode, path, family(config), total / GIB


def recommend(mode, vram, size=0):
    # Conservative starting values, not a guarantee of fit. Never use idle VRAM as total.
    llm = mode == "llm"
    small = vram < 10 or (llm and size > vram * 1.2)
    rank = 4 if small else (16 if vram >= 20 else 8)
    length = (
        (256 if small else 1024 if vram >= 20 else 512)
        if llm
        else (384 if small else 768 if vram >= 16 and mode != "sd15" else 512)
    )
    return {
        "rank": rank,
        "length": length,
        "lr": 0.0001,
        "epochs": 1,
        "accum": 4 if vram < 16 else 2,
        "limit": 0,
        "interval": 100,
        "nf4": True,
    }


def request_json(endpoint):
    with urlopen(HUB + endpoint, timeout=25) as r:
        return json.load(r)


def search(query):
    query = query.strip()
    if not query:
        return []
    rows = request_json(
        "/api/models?"
        + urlencode(
            {
                "search": query,
                "filter": "safetensors",
                "limit": 40,
                "sort": "downloads",
                "direction": -1,
                "full": "true",
            }
        )
    )
    return [
        r["id"]
        for r in rows
        if not r.get("gated")
        and not r.get("private")
        and r.get("pipeline_tag") in ("text-generation", "image-text-to-text")
        and not re.search(r"gguf|gptq|awq|bnb-|fp8|4bit|8bit", r["id"], re.IGNORECASE)
    ]


def plan(repo):
    if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", repo):
        raise ValueError(tr("unsupported"))
    meta = request_json("/api/models/" + repo + "?blobs=true")
    sha = meta["sha"]
    if not re.fullmatch("[0-9a-f]{40}", sha) or meta.get("gated") or meta.get("private"):
        raise ValueError(tr("unsupported"))
    files = {
        f["rfilename"]: f
        for f in meta["siblings"]
        if f["rfilename"] in FILES or WEIGHT.fullmatch(f["rfilename"])
    }
    if "config.json" not in files or not set(files).intersection(TOKEN):
        raise ValueError(tr("hf"))
    base = f"/{repo}/resolve/{sha}/"
    config = request_json(base + "config.json")
    if config.get("quantization_config"):
        raise ValueError(tr("quant"))
    index = "model.safetensors.index.json"
    names = (
        set(request_json(base + index)["weight_map"].values()) if index in files else {"model.safetensors"}
    )
    if not names or not names.issubset(files) or not all(WEIGHT.fullmatch(n) for n in names):
        raise ValueError(tr("shards"))
    selected = {n: f for n, f in files.items() if n in FILES or n in names}
    return repo, sha, selected, sum(f["size"] for f in selected.values())


def download(info, stop, progress, root=LOCAL / "models"):
    repo, sha, files, total = info
    root.mkdir(parents=True, exist_ok=True)
    dest = root / (repo.replace("/", "--") + "-" + sha[:12])
    if dest.exists():
        return inspect_model(str(dest))[1]
    if shutil.disk_usage(root).free < total + 64 * 1024**2:
        raise OSError(tr("disk"))
    done = 0
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "model"
        folder.mkdir()
        for name, meta in files.items():
            if stop.is_set():
                raise InterruptedError
            expected = (meta.get("lfs") or {}).get("sha256")
            digest = hashlib.sha256()
            file = folder / name
            with urlopen(f"{HUB}/{repo}/resolve/{sha}/{name}", timeout=60) as src, file.open("xb") as f:
                while chunk := src.read(1024 * 1024):
                    if stop.is_set():
                        raise InterruptedError
                    digest.update(chunk)
                    f.write(chunk)
                    done += len(chunk)
                    progress(done, total)
            if file.stat().st_size != meta["size"] or (expected and expected != digest.hexdigest()):
                raise OSError(tr("integrity", name))
        inspect_model(str(folder))
        if stop.is_set():
            raise InterruptedError
        folder.rename(dest)
    return dest
