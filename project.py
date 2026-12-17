"""Shared project validation. No ML packages needed for the desktop UI."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
RUNS = ROOT / "runs"
MODES = {"llm": "LLM · 소설 / 대화", "sdxl": "이미지 · SDXL", "sd15": "이미지 · SD 1.5"}
DEFAULTS = dict(name="my-lora", model="", data="", rank=8, epochs=1, lr=0.0001,
                accum=4, length=512, limit=0, nf4=True, caption="", interval=100, adapter="")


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


def validate(c):
    c = c.copy()
    mode = c["mode"]
    if mode not in MODES:
        raise ValueError("지원하지 않는 모델 유형입니다.")
    for k, low, high in [("rank", 1, 256), ("epochs", 1, 1000), ("accum", 1, 512),
                          ("limit", 0, 10000000), ("interval", 0, 10000000),
                          ("length", 32 if mode == "llm" else 128, 32768 if mode == "llm" else 2048)]:
        c[k] = int(c[k])
        if not low <= c[k] <= high:
            raise ValueError(f"{k} 범위 {low} ~ {high}")
    if mode != "llm" and c["length"] % 64:
        raise ValueError("이미지 해상도는 64의 배수로 설정하세요.")
    c["lr"] = float(c["lr"])
    if not 0 < c["lr"] <= 0.1:
        raise ValueError("학습률은 0보다 크고 0.1 이하여야 합니다.")
    if not c["name"].strip() or len(c["name"]) > 60 or any(
            not (ch.isalnum() or ch in " _-") for ch in c["name"]):
        raise ValueError("이름은 1~60자, 문자와 숫자, 공백, - 또는 _ 만 가능합니다.")
    for key in ("model", "data"):
        if not c[key].strip() or not Path(c[key]).exists():
            raise ValueError("기본 모델과 데이터 경로를 확인하세요.")
        c[key] = str(Path(c[key]).resolve())
    m = Path(c["model"])
    if mode == "llm":
        if not (m / "config.json").is_file() or not any(m.glob("*.safetensors")):
            raise ValueError("LLM은 config.json과 safetensors 가중치가 있는 Hugging Face 폴더가 필요합니다. GGUF는 지원하지 않습니다.")
    elif m.is_file():
        if m.suffix.lower() != ".safetensors":
            raise ValueError("이미지 모델 파일은 .safetensors만 지원합니다.")
        if not (LOCAL / mode / "model_index.json").exists():
            raise ValueError(f"먼저 python prepare_image.py {mode} 를 실행하세요.")
    elif not (m / "model_index.json").is_file():
        raise ValueError("Diffusers 모델 폴더 또는 단일 safetensors 파일을 선택하세요.")
    if c.get("adapter"):
        folder = Path(c["adapter"]).resolve()
        c["adapter"] = str(folder)
        needed = ("adapter_config.json", "adapter_model.safetensors") if mode == "llm" else ("lora.safetensors",)
        if not all((folder / f).is_file() for f in needed):
            raise ValueError("해당 유형의 MLCL 결과 폴더를 선택하세요.")
        prior = folder.parent / "job.json"
        if prior.is_file():
            previous = read(prior)
            if mode != previous["mode"] or c["rank"] != previous["rank"] or Path(previous["model"]).name != m.name:
                raise ValueError("이전 작업의 모델 유형, 기본 모델 이름, 랭크가 일치해야 합니다.")
    items = files(c)
    if not items:
        raise ValueError("학습할 파일이 없습니다.")
    if mode != "llm" and not c["caption"].strip():
        missing = [p for p in items if not p.with_suffix(".txt").is_file()
                   or not p.with_suffix(".txt").read_text("utf-8-sig").strip()]
        if missing:
            raise ValueError(f"캡션 누락 {len(missing)}장 · 같은 이름의 TXT 또는 기본 캡션을 입력하세요.")
    return c, len(items)
