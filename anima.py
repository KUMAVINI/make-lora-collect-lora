"""ANIMA rectified-flow LoRA training with the pinned sd-scripts model loaders."""
from pathlib import Path
import gc
import sys

import torch
from torch import nn
from safetensors.torch import load_file, save_file
from project import LOCAL, files

sys.path.insert(0, str(LOCAL / "sd_scripts"))
from library import anima_utils, qwen_image_autoencoder_kl


class Projection(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        y = self.base(x)
        return y + self.up(self.down(x.float())).to(y.dtype)


def attach(model, rank, adapter):
    model.requires_grad_(False)
    state = {}
    for name, layer in list(model.named_modules()):
        if not name.startswith("blocks.") or not isinstance(layer, nn.Linear):
            continue
        parent, field = name.rsplit(".", 1)
        if not parent.endswith((".self_attn", ".cross_attn")) or field not in (
                "q_proj", "k_proj", "v_proj", "output_proj"):
            continue
        wrapped = Projection(layer, rank)
        setattr(model.get_submodule(parent), field, wrapped)
        key = "lora_unet_" + name.replace(".", "_")
        state[key + ".lora_down.weight"] = wrapped.down.weight
        state[key + ".lora_up.weight"] = wrapped.up.weight
        state[key + ".alpha"] = torch.tensor(float(rank))
    if not state:
        raise ValueError("ANIMA 어텐션 레이어를 찾을 수 없습니다.")
    if adapter:
        saved = load_file(str(Path(adapter) / "lora.safetensors"))
        if saved.keys() != state.keys():
            raise ValueError("같은 ANIMA 구조에서 MLCL로 저장한 LoRA가 필요합니다.")
        with torch.no_grad():
            for key, tensor in state.items():
                if tensor.shape != saved[key].shape or (key.endswith(".alpha") and saved[key].item() != rank):
                    raise ValueError("ANIMA LoRA의 랭크나 크기가 일치하지 않습니다.")
                tensor.copy_(saved[key])

    def export(folder):
        folder.mkdir(parents=True, exist_ok=True)
        weights = {key: value.detach().float().cpu().contiguous() for key, value in state.items()}
        save_file(weights, str(folder / "lora.safetensors"),
                  metadata={"ss_base_model_version": "anima", "ss_network_dim": str(rank),
                            "ss_network_alpha": str(rank), "ss_network_module": "networks.lora_anima"})

    return export


@torch.no_grad()
def features(c, stop, device, dtype):
    from PIL import Image, ImageOps
    import numpy as np

    items = files(c)
    size = c["length"]
    cache = []
    print("ANIMA · Qwen3 / T5 캡션 인코딩", flush=True)
    encoder, tok = anima_utils.load_qwen3_text_encoder(c["qwen"], device=device, dtype=dtype)
    encoder.eval()
    t5 = anima_utils.load_t5_tokenizer()
    for path in items:
        if stop.exists():
            raise InterruptedError
        txt = path.with_suffix(".txt")
        caption = txt.read_text("utf-8-sig").strip() if txt.is_file() else ""
        caption = caption or c["caption"].strip()
        args = dict(return_tensors="pt", padding="max_length", truncation=True, max_length=512)
        q = tok(caption, **args).to(device)
        target = t5(caption, **args)
        h = encoder(input_ids=q.input_ids, attention_mask=q.attention_mask).last_hidden_state
        h[~q.attention_mask.bool()] = 0
        cache.append([h.cpu(), q.attention_mask.cpu(), target.input_ids, target.attention_mask])
    del encoder, h, q
    torch.cuda.empty_cache()
    print("ANIMA · Qwen Image VAE", flush=True)
    vae = qwen_image_autoencoder_kl.load_vae(c["vae"], device="cpu", disable_mmap=True)
    vae.eval().requires_grad_(False).to(device=device, dtype=dtype)
    for i, path in enumerate(items):
        if stop.exists():
            raise InterruptedError
        with Image.open(path) as raw:
            im = ImageOps.fit(ImageOps.exif_transpose(raw).convert("RGB"), (size, size),
                              method=Image.Resampling.LANCZOS)
        x = torch.tensor(np.asarray(im), device=device).permute(2, 0, 1).float()[None] / 127.5 - 1
        z = vae.encode_pixels_to_latents(x)
        if z.ndim == 5:
            z = z.squeeze(2)
        cache[i].append(z.to(dtype).cpu())
        if i % 10 == 0 or i + 1 == len(items):
            print(f"ANIMA · 이미지 {i+1}/{len(items)}", flush=True)
    return cache


def build(c, stop, device, dtype):
    cache = features(c, stop, device, dtype)
    gc.collect()
    torch.cuda.empty_cache()
    if stop.exists():
        raise InterruptedError
    print("ANIMA · DiT 로딩", flush=True)
    model = anima_utils.load_anima_model(device, c["model"], "torch", False, "cpu", dtype)
    model.to(device=device, dtype=dtype)
    export = attach(model, c["rank"], c.get("adapter"))
    model.enable_gradient_checkpointing()
    model.train()

    def loss(index):
        hidden, source_mask, ids, target_mask, z = (v.to(device) for v in cache[index])
        noise = torch.randn_like(z)
        t = torch.randn(1, device=device).sigmoid()
        noisy = torch.lerp(z, noise, t.to(dtype)).unsqueeze(2).requires_grad_()
        pad = z.new_zeros((1, 1, *z.shape[-2:]))
        pred = model(noisy, t, hidden, padding_mask=pad, target_input_ids=ids,
                     target_attention_mask=target_mask, source_attention_mask=source_mask)
        return nn.functional.mse_loss(pred.squeeze(2).float(), noise.float() - z.float())

    return model, len(cache), loss, export
