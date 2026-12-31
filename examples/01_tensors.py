"""01 — Create tensors, inspect their shape/dtype, and reduce values."""

import torch


def main() -> None:  # noqa: D103 -- routine entry point or override
    scores = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    print(f"shape={tuple(scores.shape)} dtype={scores.dtype}")
    print(f"sum={scores.sum().item():.1f} mean={scores.mean().item():.1f}")
    print("OK: tensors")


if __name__ == "__main__":
    main()
