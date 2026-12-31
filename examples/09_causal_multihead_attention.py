"""09 — Add a causal mask and split channels across multiple attention heads."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def manual_causal_mha(
    x: Tensor,
    w_qkv: nn.Linear,
    w_out: nn.Linear,
    n_head: int,
) -> tuple[Tensor, Tensor]:
    """Manual multi-head causal self-attention returning (output, attn_weights)."""
    batch, seq_len, channels = x.shape
    head_dim = channels // n_head

    q, k, v = w_qkv(x).split(channels, dim=-1)
    q = q.view(batch, seq_len, n_head, head_dim).transpose(1, 2)
    k = k.view(batch, seq_len, n_head, head_dim).transpose(1, 2)
    v = v.view(batch, seq_len, n_head, head_dim).transpose(1, 2)

    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
    scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)

    out = (weights @ v).transpose(1, 2).contiguous().view(batch, seq_len, channels)
    projected: Tensor = w_out(out)
    return projected, weights


def main() -> None:  # noqa: D103 -- routine entry point or override
    torch.manual_seed(0)
    batch, seq_len, channels, n_head = 2, 6, 16, 4
    head_dim = channels // n_head
    x = torch.randn(batch, seq_len, channels)
    w_qkv = nn.Linear(channels, 3 * channels)
    w_out = nn.Linear(channels, channels)

    manual_out, weights = manual_causal_mha(x, w_qkv, w_out, n_head)

    # Compare against PyTorch's fused causal SDPA using the same projections.
    q, k, v = w_qkv(x).split(channels, dim=-1)
    q = q.view(batch, seq_len, n_head, head_dim).transpose(1, 2)
    k = k.view(batch, seq_len, n_head, head_dim).transpose(1, 2)
    v = v.view(batch, seq_len, n_head, head_dim).transpose(1, 2)
    fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    fused_out = w_out(fused.transpose(1, 2).contiguous().view(batch, seq_len, channels))
    max_diff = (manual_out - fused_out).abs().max().item()

    # Verify causality: changing token 3 must not alter outputs at positions 0..2.
    x_perturbed = x.clone()
    x_perturbed[:, 3:, :] += 5.0
    perturbed_out, _ = manual_causal_mha(x_perturbed, w_qkv, w_out, n_head)
    past_diff = (manual_out[:, :3] - perturbed_out[:, :3]).abs().max().item()
    future_weight = torch.triu(weights, diagonal=1).abs().max().item()

    print(f"output_shape={tuple(manual_out.shape)} heads={n_head} head_dim={head_dim}")
    print(f"max_diff_vs_sdpa={max_diff:.2e} future_weight={future_weight:.2e}")
    print(f"past_diff_after_future_edit={past_diff:.2e}")
    assert torch.allclose(manual_out, fused_out, atol=1e-6)
    assert future_weight == 0.0
    assert past_diff < 1e-6
    print("OK: causal multi-head attention")


if __name__ == "__main__":
    main()
