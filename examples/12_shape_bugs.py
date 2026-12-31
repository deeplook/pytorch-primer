"""12 — Reproduce common PyTorch shape bugs, read their errors, and fix them."""

import torch
from torch import nn
from torch.nn import functional as F


def main() -> None:  # noqa: D103 -- routine entry point or override
    # Bug 1: silent broadcasting bug — (4, 1) - (4,) becomes (4, 4) instead of (4,).
    preds = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    targets = torch.tensor([1.0, 2.0, 3.0, 4.0])
    silent_diff = preds - targets
    fixed_diff = preds.squeeze(-1) - targets
    print(
        f"silent_broadcast_shape={tuple(silent_diff.shape)} fixed={tuple(fixed_diff.shape)}"
    )
    assert silent_diff.shape == (4, 4)
    assert fixed_diff.shape == (4,) and fixed_diff.abs().max().item() == 0.0

    # Bug 2: Linear input feature mismatch -> RuntimeError.
    layer = nn.Linear(8, 3)
    bad_input = torch.randn(2, 5)
    try:
        layer(bad_input)
    except RuntimeError as exc:
        err_matmul = str(exc).splitlines()[0]
    else:
        raise AssertionError("Expected a RuntimeError for mismatched Linear input")
    good_out = layer(torch.randn(2, 8))
    print(f"matmul_error={err_matmul!r} fixed_shape={tuple(good_out.shape)}")

    # Bug 3: CrossEntropyLoss on 3D sequence logits (B, T, V) without flattening.
    logits = torch.randn(2, 6, 10)  # batch=2, seq_len=6, vocab=10
    token_targets = torch.randint(0, 10, (2, 6))
    try:
        F.cross_entropy(logits, token_targets)
    except RuntimeError as exc:
        err_ce = str(exc).splitlines()[0]
    else:
        raise AssertionError("Expected a RuntimeError for unflattened 3D logits")
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), token_targets.view(-1))
    print(f"ce_error={err_ce!r} fixed_loss={loss.item():.3f}")
    assert torch.isfinite(loss)
    print("OK: shape bugs")


if __name__ == "__main__":
    main()
