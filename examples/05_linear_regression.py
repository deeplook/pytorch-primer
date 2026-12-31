"""05 — Fit y = 2x + 1 with gradient descent."""

import torch
from torch import nn


def main() -> None:  # noqa: D103 -- routine entry point or override
    torch.manual_seed(0)
    inputs = torch.tensor([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
    targets = 2 * inputs + 1

    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.MSELoss()

    for _ in range(300):
        prediction = model(inputs)
        loss = loss_fn(prediction, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    weight = model.weight.item()
    bias = model.bias.item()
    final_loss = loss_fn(model(inputs), targets).item()
    print(f"weight={weight:.3f} bias={bias:.3f} loss={final_loss:.6f}")
    assert abs(weight - 2.0) < 0.01
    assert abs(bias - 1.0) < 0.01
    print("OK: linear regression")


if __name__ == "__main__":
    main()
