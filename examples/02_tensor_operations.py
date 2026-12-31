"""02 — Use broadcasting, matrix multiplication, and tensor reductions."""

import torch


def main() -> None:  # noqa: D103 -- routine entry point or override
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    offset = torch.tensor([10.0, 20.0])
    weights = torch.tensor([[1.0, 0.0], [0.0, 2.0]])

    shifted = features + offset
    projected = features @ weights
    print(f"broadcast={shifted.tolist()}")
    print(f"matmul={projected.tolist()}")
    print(f"column_sums={features.sum(dim=0).tolist()}")
    print("OK: operations")


if __name__ == "__main__":
    main()
