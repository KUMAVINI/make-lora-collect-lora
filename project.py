"""Shared project validation. No ML packages needed for the desktop UI."""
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
        raise ValueError("safetensors 파일을 선택하세요.")
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length < 100_000_000:
            raise ValueError("safetensors 헤더를 읽을 수 없습니다.")
        return json.loads(f.read(length))


def is_anima(keys):
    return any(prefix + "blocks.0.self_attn.q_proj.weight" in keys and
               prefix + "llm_adapter.embed.weight" in keys
               for prefix in ("net.", "model.diffusion_model.", ""))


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
    elif mode == "anima":
        if not (LOCAL / "sd_scripts/library/anima_utils.py").is_file():
            raise ValueError("install.cmd에서 이미지 환경을 설치하세요.")
        if not is_anima(header(m)):
            raise ValueError("ANIMA DiT 기본 모델이 필요합니다. LoRA, SDXL은 사용할 수 없습니다.")
        for key, label, marker in (("qwen", "Qwen3 0.6B", "embed_tokens.weight"),
                                   ("vae", "Qwen Image VAE", "conv1.weight")):
            aux = Path(c.get(key, ""))
            if not aux.is_file() or not any(k.endswith(marker) for k in header(aux)):
                raise ValueError(f"ANIMA 보조 모델에서 {label} 파일을 확인하세요.")
            c[key] = str(aux.resolve())
    elif m.is_file():
        if is_anima(header(m)):
            raise ValueError("ANIMA 모델입니다. ANIMA 탭에서 학습하세요.")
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
