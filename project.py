"""Shared project validation. No ML packages needed for the desktop UI."""
from i18n import tr
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
RUNS = ROOT / "runs"
MODES = {"llm": "LLM · 소설 / 대화", "sdxl": "이미지 · SDXL", "sd15": "이미지 · SD 1.5", "anima": "이미지 · ANIMA"}
DEFAULTS = dict(name="my-lora", model="", data="", rank=8, epochs=1, lr=0.0001,
                accum=4, length=512, limit=0, nf4=True, caption="", interval=100, adapter="", qwen="", vae="")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def engine(mode):
    kind = "llm" if mode == "llm" else "image"
    cfg = LOCAL / "engines.json"
    override = read(cfg).get(kind) if cfg.exists() else None
    exe = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return Path(override) if override else ROOT / (".venv-" + kind) / exe


def files(c):
    path = Path(c["data"])
    suffixes = (".txt", ".jsonl") if c["mode"] == "llm" else (".png", ".jpeg", ".jpg", ".webp")
    items = [path] if path.is_file() else sorted(path.rglob("*"))
    return [f for f in items if f.is_file() and f.suffix.lower() in suffixes and f.stat().st_size]


def header(path):
    if path.suffix.lower() != ".safetensors" or not path.is_file():
        raise ValueError(tr("safe"))
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length < 100_000_000:
            raise ValueError(tr("header"))
        return json.loads(f.read(length))


def is_anima(keys):
    return any(prefix + "blocks.0.self_attn.q_proj.weight" in keys and
               prefix + "llm_adapter.embed.weight" in keys
               for prefix in ("net.", "model.diffusion_model.", ""))


def validate(c):
    c = c.copy()
    mode = c["mode"]
    if mode not in MODES:
        raise ValueError(tr("unsupported"))
    for k, low, high in [("rank", 1, 256), ("epochs", 1, 1000), ("accum", 1, 512),
                          ("limit", 0, 10000000), ("interval", 0, 10000000),
                          ("length", 32 if mode == "llm" else 128, 32768 if mode == "llm" else 2048)]:
        try:
            c[k] = int(c[k])
        except ValueError:
            raise ValueError(tr("number", tr("size" if k == "length" and mode != "llm" else k))) from None
        if not low <= c[k] <= high:
            raise ValueError(tr("range", tr("size" if k == "length" and mode != "llm" else k), low, high))
    if mode != "llm" and c["length"] % 64:
        raise ValueError(tr("multiple"))
    try:
        c["lr"] = float(c["lr"])
    except ValueError:
        raise ValueError(tr("number", tr("lr"))) from None
    if not 0 < c["lr"] <= 0.1:
        raise ValueError(tr("rate"))
    if not c["name"].strip() or len(c["name"]) > 60 or any(
            not (ch.isalnum() or ch in " _-") for ch in c["name"]):
        raise ValueError(tr("badname"))
    for key in ("model", "data"):
        if not c[key].strip() or not Path(c[key]).exists():
            raise ValueError(tr("paths"))
        c[key] = str(Path(c[key]).resolve())
    m = Path(c["model"])
    if mode == "llm":
        if not (m / "config.json").is_file() or not any(m.glob("*.safetensors")):
            raise ValueError(tr("hf"))
    elif mode == "anima":
        if not (LOCAL / "sd_scripts/library/anima_utils.py").is_file():
            raise ValueError(tr("setup_image"))
        if not is_anima(header(m)):
            raise ValueError(tr("dit"))
        for key, label, marker in (("qwen", "Qwen3 0.6B", "embed_tokens.weight"),
                                   ("vae", "Qwen Image VAE", "conv1.weight")):
            aux = Path(c.get(key, ""))
            if not aux.is_file() or not any(k.endswith(marker) for k in header(aux)):
                raise ValueError(tr("component", label))
            c[key] = str(aux.resolve())
    elif m.is_file():
        if is_anima(header(m)):
            raise ValueError(tr("wrong"))
        if m.suffix.lower() != ".safetensors":
            raise ValueError(tr("imgtype"))
        if not (LOCAL / mode / "model_index.json").exists():
            raise ValueError(tr("download", mode))
    elif not (m / "model_index.json").is_file():
        raise ValueError(tr("diff"))
    if c.get("adapter"):
        folder = Path(c["adapter"]).resolve()
        c["adapter"] = str(folder)
        needed = ("adapter_config.json", "adapter_model.safetensors") if mode == "llm" else ("lora.safetensors",)
        if not all((folder / f).is_file() for f in needed):
            raise ValueError(tr("output"))
        prior = folder.parent / "job.json"
        if prior.is_file():
            previous = read(prior)
            if mode != previous["mode"] or c["rank"] != previous["rank"] or Path(previous["model"]).name != m.name:
                raise ValueError(tr("match"))
    items = files(c)
    if not items:
        raise ValueError(tr("nofiles"))
    if mode != "llm" and not c["caption"].strip():
        missing = [p for p in items if not p.with_suffix(".txt").is_file()
                   or not p.with_suffix(".txt").read_text("utf-8-sig").strip()]
        if missing:
            raise ValueError(tr("missing", len(missing)))
    return c, len(items)
