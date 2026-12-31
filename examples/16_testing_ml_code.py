"""16 — Property-style checks for ML models: shapes, loss decrease, and invariances."""

import torch
from _common import TinyGPT, TinyGPTConfig
from torch import Tensor


def make_toy_gpt(vocab_size: int = 32, block_size: int = 16) -> TinyGPT:
    """Reset the global seed and construct a small deterministic GPT for property checks."""
    torch.manual_seed(0)
    return TinyGPT(
        TinyGPTConfig(
            vocab_size=vocab_size,
            block_size=block_size,
            n_embd=32,
            n_head=2,
            n_layer=1,
        )
    )


def check_output_contract(model: TinyGPT) -> None:
    """Assert that logits have batch/sequence/vocabulary axes and loss is finite."""
    idx = torch.randint(0, model.config.vocab_size, (3, 10))
    targets = torch.randint(0, model.config.vocab_size, (3, 10))
    logits, loss = model(idx, targets)
    assert logits.shape == (3, 10, model.config.vocab_size)
    assert isinstance(loss, Tensor) and torch.isfinite(loss)


def check_one_step_decreases_loss(model: TinyGPT) -> float:
    """Update model weights once and return the asserted reduction in training loss."""
    torch.manual_seed(1)
    idx = torch.randint(0, model.config.vocab_size, (4, 12))
    targets = torch.randint(0, model.config.vocab_size, (4, 12))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    _, before = model(idx, targets)
    assert isinstance(before, Tensor)
    optimizer.zero_grad(set_to_none=True)
    before.backward()  # type: ignore[no-untyped-call]
    optimizer.step()
    _, after = model(idx, targets)
    assert isinstance(after, Tensor)
    assert after.item() < before.item()
    return before.item() - after.item()


def check_causality_and_batch_independence(model: TinyGPT) -> None:
    """Assert future-token and other-batch edits leave earlier logits unchanged."""
    model.eval()
    torch.manual_seed(2)
    idx = torch.randint(0, model.config.vocab_size, (2, 10))
    with torch.no_grad():
        base, _ = model(idx)

        # Mutating future tokens (>= 5) must not change logits at positions < 5.
        future_edited = idx.clone()
        future_edited[:, 5:] = (future_edited[:, 5:] + 1) % model.config.vocab_size
        after_future, _ = model(future_edited)
        assert torch.allclose(base[:, :5], after_future[:, :5], atol=1e-5)

        # Mutating batch item 1 must not change batch item 0 (no cross-batch leakage).
        batch_edited = idx.clone()
        batch_edited[1] = (batch_edited[1] + 3) % model.config.vocab_size
        after_batch, _ = model(batch_edited)
        assert torch.allclose(base[0], after_batch[0], atol=1e-5)


def main() -> None:  # noqa: D103 -- routine entry point or override
    model = make_toy_gpt()
    check_output_contract(model)
    check_causality_and_batch_independence(model)
    drop = check_one_step_decreases_loss(model)
    print(f"one_step_loss_drop={drop:.4f} properties=shape,finite,causal,batch_indep")
    print("OK: testing ml code")


if __name__ == "__main__":
    main()
