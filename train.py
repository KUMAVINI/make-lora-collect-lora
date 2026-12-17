"""Single-GPU local training worker. The GUI and CLI use this same entry point."""
import gc
import json
import math
import os
from pathlib import Path
import random
import sys

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HUB_KERNELS="0",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from project import LOCAL, files, read, validate, save

DEVICE = "cuda"
DTYPE = torch.float32


def records(path, tok):
    if path.suffix.lower() == ".txt":
        text = path.read_text("utf-8-sig")
        if text.strip():
            yield text, True
        return
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row.get("text"), str) and row["text"].strip():
                yield row["text"], True
            elif row.get("messages"):
                yield tok.apply_chat_template(row["messages"], tokenize=False), False
            else:
                raise ValueError(f"{path.name} {number}행에 text 또는 messages가 필요합니다.")


def language(c, stop):
    import transformers as tf
    base = c["model"]
    tok = tf.AutoTokenizer.from_pretrained(base, local_files_only=True)
    blocks = []
    size = c["length"]
    for path in files(c):
        for text, specials in records(path, tok):
            if stop.exists():
                raise InterruptedError
            ids = tok(text, add_special_tokens=specials, verbose=False)["input_ids"]
            if ids and tok.eos_token_id is not None and ids[-1] != tok.eos_token_id:
                ids.append(tok.eos_token_id)
            for i in range(0, len(ids)-1, size-1):
                blocks.append(torch.tensor(ids[i:i+size], dtype=torch.long))
    if not blocks:
        raise ValueError("학습할 토큰이 없습니다.")
    print(f"학습 구간 {len(blocks):,}개", flush=True)
    opts = dict(local_files_only=True, use_safetensors=True, dtype=DTYPE)
    if c["nf4"]:
        if DEVICE != "cuda":
            raise ValueError("QLoRA는 CUDA가 필요합니다. CPU 사용 시 NF4를 끄세요.")
        opts.update(device_map={"": 0}, quantization_config=tf.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=DTYPE,
            bnb_4bit_use_double_quant=True))
    config = read(Path(base) / "config.json")
    arch = (config.get("architectures") or [""])[0]
    multimodal = arch.endswith("ForConditionalGeneration") and "text_config" in config
    cls = tf.AutoModelForImageTextToText if multimodal else tf.AutoModelForCausalLM
    if arch == "Gemma4UnifiedForConditionalGeneration":
        cls = tf.Gemma4UnifiedForConditionalGeneration
    model = cls.from_pretrained(base, **opts)
    model.config.use_cache = False
    if c["nf4"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.to(DEVICE)
        if DEVICE == "cuda" and model.supports_gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = [name for name, _ in model.named_modules()
               if name.split(".")[-1] in ("q_proj", "k_proj", "v_proj", "o_proj", "c_attn")
               and (not multimodal or "language_model" in name)]
    if not targets:
        raise ValueError("지원되는 언어 모델 어텐션 레이어를 찾을 수 없습니다.")
    if c.get("adapter"):
        from peft import PeftModel
        if read(Path(c["adapter"]) / "adapter_config.json")["r"] != c["rank"]:
            raise ValueError("기존 어댑터 랭크와 일치하지 않습니다.")
        model = PeftModel.from_pretrained(model, c["adapter"], is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(model, LoraConfig(r=c["rank"], lora_alpha=2*c["rank"],
                               target_modules=targets, lora_dropout=0.05, bias="none"))
    model.train()

    def loss(index):
        batch = blocks[index].unsqueeze(0).to(DEVICE)
        return model(input_ids=batch, labels=batch, use_cache=False).loss

    def export(folder):
        model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
        # Keep the private local base path out of the distributed adapter.
        path = folder / "adapter_config.json"
        cfg = read(path)
        cfg["base_model_name_or_path"] = Path(base).name
        save(path, cfg)
        (folder / "README.md").unlink(missing_ok=True)

    return model, len(blocks), loss, export


def images(c, stop):
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline, DDPMScheduler
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import get_peft_model_state_dict
    from PIL import Image, ImageOps
    import numpy as np

    xl = c["mode"] == "sdxl"
    cls = StableDiffusionXLPipeline if xl else StableDiffusionPipeline
    opts = dict(torch_dtype=DTYPE, local_files_only=True, use_safetensors=True)
    if not xl:
        opts.update(safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    base = c["model"]
    if Path(base).is_file():
        pipe = cls.from_single_file(base, config=str(LOCAL / c["mode"]), **opts)
    else:
        pipe = cls.from_pretrained(base, **opts)
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    unet = pipe.unet.requires_grad_(False)
    encoders = [pipe.text_encoder] + ([pipe.text_encoder_2] if xl else [])
    for encoder in encoders:
        encoder.requires_grad_(False).eval().to(DEVICE)
    vae = pipe.vae.requires_grad_(False).eval().to(device=DEVICE, dtype=torch.float32)
    vae.enable_tiling()
    size = c["length"]
    cache = []
    items = files(c)
    with torch.no_grad():
        for i, path in enumerate(items, 1):
            if stop.exists():
                raise InterruptedError
            side = path.with_suffix(".txt")
            caption = side.read_text("utf-8-sig").strip() if side.is_file() else ""
            caption = caption or c["caption"].strip()
            with Image.open(path) as raw:
                im = ImageOps.exif_transpose(raw).convert("RGB")
                w, h = im.size
                im = ImageOps.fit(im, (size, size), method=Image.Resampling.LANCZOS)
            x = torch.tensor(np.asarray(im), device=DEVICE).permute(2,0,1).float()[None] / 127.5 - 1
            z = vae.encode(x).latent_dist.sample() * vae.config.scaling_factor
            codes = pipe.encode_prompt(prompt=caption, device=DEVICE, num_images_per_prompt=1,
                                       do_classifier_free_guidance=False)
            extra = {}
            if xl:
                ratio = size / min(w, h)
                crop = [h, w, round((h*ratio-size)/2), round((w*ratio-size)/2), size, size]
                extra = dict(text_embeds=codes[2].cpu(), time_ids=torch.tensor([crop], dtype=DTYPE))
            cache.append((z.cpu().to(DTYPE), codes[0].cpu(), extra))
            if i == 1 or i % 10 == 0 or i == len(items):
                print(f"이미지 인코딩 {i}/{len(items)}", flush=True)
    if c.get("adapter"):
        pipe.load_lora_weights(c["adapter"], weight_name="lora.safetensors",
                               adapter_name="default", local_files_only=True)
        for name, param in unet.named_parameters():
            param.requires_grad_(".lora_A." in name or ".lora_B." in name)
        if not any(p.requires_grad for p in unet.parameters()):
            raise ValueError("UNet LoRA 레이어를 찾을 수 없습니다.")
    del encoder, encoders, vae, pipe, codes, x, z
    gc.collect()
    torch.cuda.empty_cache()
    unet.to(DEVICE)
    if not c.get("adapter"):
        unet.add_adapter(LoraConfig(r=c["rank"], lora_alpha=c["rank"], init_lora_weights="gaussian",
                                target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if DEVICE == "cuda":
        unet.enable_gradient_checkpointing()
    unet.train()

    def loss(index):
        z, emb, extra = cache[index]
        z = z.to(DEVICE)
        noise = torch.randn_like(z)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=DEVICE)
        noisy = scheduler.add_noise(z, noise, t)
        target = noise
        if scheduler.config.prediction_type == "v_prediction":
            target = scheduler.get_velocity(z, noise, t)
        elif scheduler.config.prediction_type != "epsilon":
            raise ValueError("지원되지 않는 노이즈 예측 방식입니다.")
        pred = unet(noisy, t, encoder_hidden_states=emb.to(DEVICE),
                    added_cond_kwargs={k: v.to(DEVICE) for k,v in extra.items()}).sample
        return torch.nn.functional.mse_loss(pred.float(), target.float())

    def export(folder):
        weights = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
        cls.save_lora_weights(str(folder), unet_lora_layers=weights, safe_serialization=True,
                              weight_name="lora.safetensors")

    return unet, len(cache), loss, export


def train(path, *, cpu_test=False):
    global DEVICE, DTYPE
    c, count = validate(read(path))
    DEVICE = "cpu" if cpu_test else "cuda"
    if not cpu_test:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            raise RuntimeError("CUDA GPU를 찾을 수 없습니다. NVIDIA 드라이버 및 CUDA용 PyTorch 설치를 확인하세요.")
        free, total = torch.cuda.mem_get_info()
        print(f"GPU · {torch.cuda.get_device_name(0)} · 여유 VRAM {free / 2**30:.1f}/{total / 2**30:.1f} GiB", flush=True)
        DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    else:
        DTYPE = torch.float32
    root = path.parent
    stop = root / "STOP"
    torch.manual_seed(42)
    rng = random.Random(42)
    print(f"{DEVICE} · {DTYPE} · 파일 {count}개", flush=True)
    if (root / "final").exists():
        raise FileExistsError("이미 완료된 작업입니다. 새 작업으로 시작하세요.")
    if stop.exists():
        raise InterruptedError
    if c["mode"] == "anima":
        from anima import build
        model, n, loss, export = build(c, stop, DEVICE, DTYPE)
    else:
        builder = language if c["mode"] == "llm" else images
        model, n, loss, export = builder(c, stop)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any(p.device.type != DEVICE for p in params):
        raise RuntimeError("LoRA 학습 가중치가 선택한 장치에 없습니다.")
    print(f"LoRA · {sum(p.numel() for p in params):,} parameters · {params[0].device}", flush=True)
    optimizer = torch.optim.AdamW(params, lr=c["lr"], weight_decay=0)
    steps = math.ceil(n / c["accum"]) * c["epochs"]
    steps = min(steps, c["limit"] or steps)
    step = 0
    for epoch in range(c["epochs"]):
        order = list(range(n))
        rng.shuffle(order)
        for start in range(0, n, c["accum"]):
            group = order[start:start+c["accum"]]
            optimizer.zero_grad(set_to_none=True)
            value = 0.
            for idx in group:
                if stop.exists():
                    if step:
                        export(root / "partial")
                    raise InterruptedError
                with torch.autocast(DEVICE, dtype=DTYPE, enabled=DTYPE == torch.bfloat16):
                    current = loss(idx) / len(group)
                if not torch.isfinite(current):
                    raise ValueError("손실이 유한하지 않습니다. 학습률과 데이터셋을 확인하세요.")
                current.backward()
                value += current.item()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
            print(f"STEP {step}/{steps} · epoch {epoch+1} · loss {value:.5f}", flush=True)
            if step == steps:
                export(root / "final")
                print("SAVED final", flush=True)
                return
            if c["interval"] and step % c["interval"] == 0:
                export(root / f"step-{step:06d}")


if __name__ == "__main__":
    try:
        train(Path(sys.argv[1]).resolve())
    except InterruptedError:
        print("중지됨", flush=True)
        sys.exit(2)
    except torch.cuda.OutOfMemoryError:
        print("VRAM 부족 · 다른 모델을 내리거나 길이, 해상도 또는 랭크를 줄이세요.", flush=True)
        sys.exit(1)
