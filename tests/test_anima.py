"""Train and reload a tiny random ANIMA with synthetic inputs only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from train import train
from project import DEFAULTS, save, is_anima, header
import anima
from library.anima_models import Anima, LLMAdapter
from transformers import Qwen3Config, Qwen3Model


def tiny_dit(*args):
    torch.manual_seed(123)
    model = Anima(max_img_h=64, max_img_w=64, max_frames=4, in_channels=16, out_channels=16,
                  patch_spatial=2, patch_temporal=1, model_channels=128, num_blocks=1, num_heads=2,
                  crossattn_emb_channels=32, pos_emb_cls="rope3d", rope_enable_fps_modulation=False,
                  use_adaln_lora=True, adaln_lora_dim=16)
    model.use_llm_adapter = True
    model.llm_adapter = LLMAdapter(32, 32, 32, num_layers=1, num_heads=2, self_attn=True)
    for p in model.parameters():
        if p.ndim == 2 and not p.detach().any():
            torch.nn.init.normal_(p, std=.03)
    return model


def tiny_encoder(path, device, dtype):
    cfg = Qwen3Config(vocab_size=151936, hidden_size=32, num_hidden_layers=1, intermediate_size=64,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=16)
    return Qwen3Model(cfg).to(device=device, dtype=dtype), anima.anima_utils.load_qwen3_tokenizer(path)


def tiny_vae(*args, **kwargs):
    return anima.qwen_image_autoencoder_kl.AutoencoderKLQwenImage(base_dim=8, num_res_blocks=1)


if __name__ == "__main__":
    gpu = "--gpu" in sys.argv
    if gpu:
        torch.cuda.set_per_process_memory_fraction(0.04)
    with TemporaryDirectory() as td:
        p = Path(td)
        base, q, vae = [p / (v + ".safetensors") for v in ("dit", "qwen", "vae")]
        for prefix in ["net.", "model.diffusion_model."]:
            save_file({prefix+k: torch.zeros(1) for k in
                       ["blocks.0.self_attn.q_proj.weight", "llm_adapter.embed.weight"]}, str(base))
            assert is_anima(header(base))
        save_file({"model.embed_tokens.weight": torch.zeros(1)}, str(q))
        save_file({"conv1.weight": torch.zeros(1)}, str(vae))
        Image.new("RGB", (160, 128), "blue").save(p / "sample.png")
        (p / "sample.txt").write_text("blue square", "utf8")
        job = dict(DEFAULTS, model=str(base), qwen=str(q), vae=str(vae), mode="anima",
                   data=str(p), length=128, accum=1, rank=2)
        with patch.object(anima.anima_utils, "load_anima_model", tiny_dit), \
             patch.object(anima.anima_utils, "load_qwen3_text_encoder", tiny_encoder), \
             patch.object(anima.qwen_image_autoencoder_kl, "load_vae", tiny_vae):
            for i in range(2):
                root = p / str(i)
                save(root / "job.json", job)
                train(root / "job.json", cpu_test=not gpu)
                path = root / "final" / "lora.safetensors"
                weights = load_file(str(path))
                assert not is_anima(header(path))
                assert len(weights) == 24 and all(k.startswith("lora_unet_blocks_0_") for k in weights)
                assert any(t.abs().sum() for k,t in weights.items() if "lora_up" in k)
                if i:
                    assert any((weights[k] != previous[k]).any() for k in weights)
                previous = weights
                job["adapter"] = str(path.parent)
    print("ANIMA OK")
