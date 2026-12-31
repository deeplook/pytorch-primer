"""14 — Verify gradients with autograd.gradcheck and catch detached tensors."""

import math

import torch
from torch import Tensor, nn
from torch.autograd import gradcheck
from torch.nn import functional as F


def scaled_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Compute non-causal scaled dot-product attention over the penultimate dimension."""
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    return F.softmax(scores, dim=-1) @ v


def main() -> None:  # noqa: D103 -- routine entry point or override
    # 1. Finite-difference gradient check requires float64 for numerical precision.
    torch.manual_seed(0)
    q = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    v = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    passed = gradcheck(scaled_attention, (q, k, v), eps=1e-6, atol=1e-4)
    assert passed

    # 2. Catching a detached tensor: .detach() silently breaks gradient flow.
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 2)
    x = torch.randn(3, 4)

    broken_loss = head(encoder(x).detach()).pow(2).mean()
    broken_loss.backward()
    broken_grad = encoder.weight.grad
    assert broken_grad is None

    encoder.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)
    fixed_loss = head(encoder(x)).pow(2).mean()
    fixed_loss.backward()
    fixed_grad = encoder.weight.grad
    assert fixed_grad is not None and fixed_grad.abs().sum().item() > 0

    print(f"gradcheck_passed={passed}")
    print(
        f"detached_encoder_grad={broken_grad} fixed_grad_norm={fixed_grad.norm().item():.4f}"
    )
    print("OK: gradient checks")


if __name__ == "__main__":
    main()
