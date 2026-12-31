"""06 — Train a binary classifier with logits and cross-entropy loss."""

import torch
from torch import nn


def main() -> None:  # noqa: D103 -- routine entry point or override
    torch.manual_seed(0)
    inputs = torch.tensor([[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]])
    labels = torch.tensor([0, 0, 1, 1])

    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(200):
        logits = model(inputs)
        loss = loss_fn(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    predictions = model(inputs).argmax(dim=1)
    accuracy = (predictions == labels).float().mean().item()
    print(f"predictions={predictions.tolist()} accuracy={accuracy:.2f}")
    assert accuracy == 1.0
    print("OK: classification")


if __name__ == "__main__":
    main()
