"""08 — Implement scaled dot-product attention and verify against PyTorch's SDPA."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def manual_attention(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    """Compute softmax(Q K^T / sqrt(d_k)) V using plain matrix multiplication."""
    d_k = q.shape[-1]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
    weights = F.softmax(scores, dim=-1)
    return weights @ v, weights


def main() -> None:  # noqa: D103 -- routine entry point or override
    torch.manual_seed(0)
    batch, seq_len, d_k = 2, 5, 8
    q = torch.randn(batch, seq_len, d_k)
    k = torch.randn(batch, seq_len, d_k)
    v = torch.randn(batch, seq_len, d_k)

    manual_out, weights = manual_attention(q, k, v)
    fused_out = F.scaled_dot_product_attention(q, k, v)
    max_diff = (manual_out - fused_out).abs().max().item()
    row_sum_err = (weights.sum(dim=-1) - 1.0).abs().max().item()

    print(
        f"output_shape={tuple(manual_out.shape)} weights_shape={tuple(weights.shape)}"
    )
    print(f"max_diff_vs_sdpa={max_diff:.2e} weight_row_sum_err={row_sum_err:.2e}")
    assert torch.allclose(manual_out, fused_out, atol=1e-6)
    assert row_sum_err < 1e-6
    print("OK: attention")


if __name__ == "__main__":
    main()
