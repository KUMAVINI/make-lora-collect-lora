"""Offline integration tests. Pass --gpu to exercise CUDA on tiny synthetic fixtures."""
import os
import sys
gpu = "--gpu" in sys.argv
if not gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
from tempfile import TemporaryDirectory
from project import DEFAULTS, save
from train import train
from safetensors.torch import load_file


def llm(base, data):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    vocab = {"<unk>":0, "a":1, "b":2, "c":3, "</s>":4}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=t, eos_token="</s>", unk_token="<unk>").save_pretrained(base)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=5, hidden_size=16, intermediate_size=32,
                                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))
    model.save_pretrained(base)
    (data / "sample.txt").write_text("a b c a c b " * 8, "utf8")
    (data / "other.jsonl").write_text('{"text":"b a c"}', "utf8")


def image(base, data, xl):
    from diffusers import (UNet2DConditionModel, AutoencoderKL, DDPMScheduler,
                           StableDiffusionPipeline, StableDiffusionXLPipeline)
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    from PIL import Image
    import json
    vocab = {"<|startoftext|>":0, "<|endoftext|>":1, "a</w>":2}
    (data / "vocab.json").write_text(json.dumps(vocab))
    (data / "merges.txt").write_text("#version: 0.2\n")
    tok = CLIPTokenizer(str(data / "vocab.json"), str(data / "merges.txt"), model_max_length=8)
    cfg = CLIPTextConfig(vocab_size=3, hidden_size=16, intermediate_size=32, projection_dim=16,
                         num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=8)
    vae = AutoencoderKL(block_out_channels=(8,8,8,8), norm_num_groups=4, latent_channels=4,
                        down_block_types=("DownEncoderBlock2D",)*4, up_block_types=("UpDecoderBlock2D",)*4,
                        sample_size=128)
    extra = dict(addition_embed_type="text_time", addition_time_embed_dim=4,
                 projection_class_embeddings_input_dim=40) if xl else {}
    net = UNet2DConditionModel(sample_size=16, in_channels=4, out_channels=4, layers_per_block=1,
          block_out_channels=(16,), norm_num_groups=4, cross_attention_dim=32 if xl else 16,
          down_block_types=("CrossAttnDownBlock2D",), up_block_types=("CrossAttnUpBlock2D",), **extra)
    cls = StableDiffusionXLPipeline if xl else StableDiffusionPipeline
    extra = dict(text_encoder_2=CLIPTextModelWithProjection(cfg), tokenizer_2=tok) if xl else dict(
                 safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    pipe = cls(vae=vae, text_encoder=CLIPTextModel(cfg), tokenizer=tok, unet=net,
               scheduler=DDPMScheduler(steps_offset=1, clip_sample=False), **extra)
    pipe.save_pretrained(base)
    Image.new("RGB", (128,152), "blue").save(data / "test.png")
    (data / "test.txt").write_text("a", "utf8")
    return pipe


if __name__ == "__main__":
    if gpu:
        import torch
        torch.cuda.set_per_process_memory_fraction(0.04)
    mode = sys.argv[1]
    with TemporaryDirectory() as td:
        root = Path(td)
        base, data = root / "base", root / "data"
        data.mkdir()
        if mode == "llm":
            llm(base, data)
        else:
            pipe = image(base, data, mode == "sdxl")
        save(root / "job.json", dict(DEFAULTS, mode=mode, model=str(base), data=str(data),
             limit=1, accum=1, length=128, rank=2, nf4="--nf4" in sys.argv))
        train(root / "job.json", cpu_test=not gpu)
        final = root / "final"
        weights = load_file(next(final.glob("*.safetensors")))
        assert any(v.abs().sum().item() for k, v in weights.items() if "lora_B" in k or "lora.up" in k)
        if mode == "llm":
            from peft import PeftModel
            from transformers import AutoModelForCausalLM
            PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), final)
        else:
            pipe.load_lora_weights(str(final), weight_name="lora.safetensors")
        next_job = root / "next" / "job.json"
        save(next_job, dict(DEFAULTS, mode=mode, model=str(base), data=str(data), adapter=str(final),
                            limit=1, accum=1, length=128, rank=2, nf4="--nf4" in sys.argv))
        train(next_job, cpu_test=not gpu)
        new = load_file(next((next_job.parent / "final").glob("*.safetensors")))
        assert any((v != new[k]).any() for k,v in weights.items())
        print(mode, "OK")
