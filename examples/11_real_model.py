"""11 — Inspect a Hugging Face GPT-2 model's tensors and map them to lessons 07-10."""

from __future__ import annotations

import argparse

import torch
from _common import TinyGPT, TinyGPTConfig
from torch import nn

TENSOR_MAP = (
    ("07 embeddings", "tok_emb.weight", "transformer.wte.weight"),
    ("07 positions", "pos_emb.weight", "transformer.wpe.weight"),
    (
        "08-09 attention QKV",
        "blocks.0.attn.c_attn.weight",
        "transformer.h.0.attn.c_attn.weight",
    ),
    (
        "08-09 attention out",
        "blocks.0.attn.c_proj.weight",
        "transformer.h.0.attn.c_proj.weight",
    ),
    ("10 block MLP", "blocks.0.mlp.net.0.weight", "transformer.h.0.mlp.c_fc.weight"),
    ("10 final norm", "ln_f.weight", "transformer.ln_f.weight"),
    ("10 LM head", "lm_head.weight", "lm_head.weight"),
)


def load_hf_gpt2(real: bool, model_id: str) -> tuple[nn.Module, str]:
    """Load either a local tiny GPT-2 config (offline) or a real HF checkpoint."""
    from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel

    if real:
        model: nn.Module = AutoModelForCausalLM.from_pretrained(model_id)
        return model, model_id

    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=256,
        n_positions=64,
        n_embd=64,
        n_layer=2,
        n_head=4,
        bos_token_id=0,
        eos_token_id=0,
    )
    return GPT2LMHeadModel(config), "local-GPT2Config (offline)"


def inspect_mapping(real: bool = False, model_id: str = "sshleifer/tiny-gpt2") -> int:
    """Print and validate TinyGPT-to-Hugging-Face parameter mappings; return the match count."""
    tiny = TinyGPT(TinyGPTConfig(vocab_size=74))
    tiny_params = dict(tiny.named_parameters())

    hf_model, source = load_hf_gpt2(real=real, model_id=model_id)
    # Use state_dict() because GPT-2 ties lm_head.weight to transformer.wte.weight.
    hf_params = hf_model.state_dict()
    total_params = sum(p.numel() for p in hf_model.parameters())

    print(f"source={source} total_tensors={len(hf_params)} params={total_params}")
    matched = 0
    for lesson, tiny_name, hf_name in TENSOR_MAP:
        assert tiny_name in tiny_params, f"Missing {tiny_name} in TinyGPT"
        assert hf_name in hf_params, f"Missing {hf_name} in {source}"
        tiny_shape = tuple(tiny_params[tiny_name].shape)
        hf_shape = tuple(hf_params[hf_name].shape)
        print(f"  {lesson:20s} | TinyGPT {tiny_shape} <-> HF {hf_name} {hf_shape}")
        matched += 1

    assert matched == len(TENSOR_MAP)
    return matched


def main() -> None:  # noqa: D103 -- routine entry point or override
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real",
        action="store_true",
        help="download a real small GPT-2 checkpoint from Hugging Face Hub",
    )
    parser.add_argument(
        "--model",
        default="sshleifer/tiny-gpt2",
        help="Hugging Face GPT-2-architecture model ID used with --real",
    )
    args = parser.parse_args()
    inspect_mapping(real=args.real, model_id=args.model)
    print("OK: real model")


if __name__ == "__main__":
    main()
