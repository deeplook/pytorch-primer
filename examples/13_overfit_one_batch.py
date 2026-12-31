"""13 — Sanity-check a training loop by overfitting a single batch to near-zero loss."""

import torch
from _common import TinyGPT, TinyGPTConfig, get_batch, load_corpus
from torch import Tensor


def main() -> None:  # noqa: D103 -- routine entry point or override
    torch.manual_seed(0)
    tokenizer, train_data, _ = load_corpus()
    config = TinyGPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=32,
        n_embd=64,
        n_head=4,
        n_layer=2,
    )
    model = TinyGPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    # Fix one tiny batch; a working model + optimizer should memorize it cleanly.
    gen = torch.Generator().manual_seed(7)
    x, y = get_batch(train_data, block_size=32, batch_size=4, generator=gen)

    _, init_loss = model(x, y)
    assert isinstance(init_loss, Tensor)
    start_loss = init_loss.item()

    model.train()
    final_loss = start_loss
    for _ in range(120):
        _, loss = model(x, y)
        assert isinstance(loss, Tensor)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        final_loss = loss.item()

    print(f"one_batch_loss start={start_loss:.3f} -> end={final_loss:.4f}")
    assert final_loss < 0.05
    print("OK: overfit one batch")


if __name__ == "__main__":
    main()
