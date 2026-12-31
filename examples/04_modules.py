"""04 — Define and run a small neural-network module."""

import torch
from torch import nn


def main() -> None:  # noqa: D103 -- routine entry point or override
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
    model.eval()

    inputs = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    with torch.no_grad():
        outputs = model(inputs)

    print(f"parameters={sum(parameter.numel() for parameter in model.parameters())}")
    print(f"output_shape={tuple(outputs.shape)}")
    print("OK: modules")


if __name__ == "__main__":
    main()
