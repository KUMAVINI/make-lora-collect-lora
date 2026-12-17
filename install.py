"""Install separate, project-local Windows CUDA environments."""
import subprocess
import sys
from project import ROOT, LOCAL, read, save
from prepare_image import prepare
from shortcut import create_shortcut


def run(*args):
    subprocess.run(list(map(str, args)), check=True, cwd=ROOT)


def main():
    opt = input("1. LLM    2. SDXL + SD 1.5 + ANIMA    3. Both\n> ").strip()
    if opt not in {"1", "2", "3"}:
        return
    tools = ROOT / ".tools"
    run(sys.executable, "-m", "venv", tools)
    run(tools / "Scripts/python.exe", "-m", "pip", "install", "uv")
    uv = tools / "Scripts/uv.exe"
    for key in ["llm", "image"]:
        llm = key == "llm"
        if opt != "3" and llm != (opt == "1"):
            continue
        folder = ROOT / (".venv-" + key)
        exe = folder / "Scripts/python.exe"
        if not exe.exists():
            run(uv, "venv", "--python", "3.12", folder)
        pip = (uv, "pip", "install", "--python", exe)
        if llm:
            run(*pip, "torch==2.14.1", "--index-url", "https://download.pytorch.org/whl/cu130")
            run(*pip, "transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0",
                "bitsandbytes==0.51.0", "sentencepiece", "protobuf", "safetensors")
        else:
            run(*pip, "torch==2.9.1", "torchvision==0.24.1", "--index-url", "https://download.pytorch.org/whl/cu128")
            run(*pip, "diffusers==0.37.1", "transformers==4.57.6", "peft==0.18.1",
                "accelerate==1.16.0", "pillow", "safetensors", "sentencepiece", "protobuf",
                "einops", "opencv-python-headless")
            for mode in ("sdxl", "sd15", "anima"):
                prepare(mode)
            run(exe, "-c", "import anima")
        run(exe, "-c", "import torch, peft; print(torch.cuda.get_device_name(0))")
        config = LOCAL / "engines.json"
        if config.exists():
            overrides = read(config)
            overrides.pop(key, None)
            save(config, overrides)
        print(key, "OK")
    try:
        create_shortcut()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Training environment installed. Desktop shortcut failed ({exc}).")
        print("Run start.cmd or retry with python shortcut.py.")


if __name__ == "__main__":
    main()
