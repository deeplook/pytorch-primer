"""03 — Let autograd calculate derivatives for a scalar loss."""

import torch


def main() -> None:  # noqa: D103 -- routine entry point or override
    values = torch.tensor([2.0, -3.0], requires_grad=True)
    loss = (values**2).sum()
    loss.backward()  # type: ignore[no-untyped-call]
    gradient = values.grad
    assert gradient is not None

    print(f"loss={loss.item():.1f}")
    print(f"gradient={gradient.tolist()}")
    print("OK: autograd")


if __name__ == "__main__":
    main()
