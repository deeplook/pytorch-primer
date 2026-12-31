"""18 — Compare float32, bfloat16, and float16 memory footprint and numerical drift."""

import torch
from _common import TinyGPT, TinyGPTConfig


def param_bytes(model: torch.nn.Module) -> int:
    """Count parameter storage in bytes, excluding buffers and optimizer state."""
    return sum(p.numel() * p.element_size() for p in model.parameters())


def main() -> None:  # noqa: D103 -- routine entry point or override
    torch.manual_seed(0)
    config = TinyGPTConfig(
        vocab_size=74, block_size=64, n_embd=128, n_head=4, n_layer=2
    )
    base = TinyGPT(config).eval()
    idx = torch.randint(0, config.vocab_size, (4, 32))

    with torch.no_grad():
        ref_logits, _ = base(idx)

    fp32_bytes = param_bytes(base)
    print(f"float32  bytes={fp32_bytes:,} max_diff=0.00e+00")

    for dtype in (torch.bfloat16, torch.float16):
        cast_model = TinyGPT(config).eval()
        cast_model.load_state_dict(base.state_dict())
        cast_model = cast_model.to(dtype=dtype)
        n_bytes = param_bytes(cast_model)
        with torch.no_grad():
            logits, _ = cast_model(idx)
        max_diff = (logits.float() - ref_logits).abs().max().item()
        print(
            f"{str(dtype).removeprefix('torch.'):8s} bytes={n_bytes:,} max_diff={max_diff:.2e}"
        )
        assert n_bytes == fp32_bytes // 2
        assert max_diff < 0.05

    # Mixed precision with autocast keeps weights in float32 while casting matmuls.
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        auto_logits, _ = base(idx)
    auto_diff = (auto_logits.float() - ref_logits).abs().max().item()
    print(f"autocast_bf16 dtype={auto_logits.dtype} max_diff={auto_diff:.2e}")
    assert auto_diff < 0.05
    print("OK: dtypes and memory")


if __name__ == "__main__":
    main()
