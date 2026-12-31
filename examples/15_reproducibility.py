"""15 — Control randomness with seeds and deterministic algorithms."""

import torch
from _common import TinyGPT, TinyGPTConfig, get_batch, load_corpus
from torch import Tensor


def run_tiny_steps(seed: int, data_seed: int, steps: int = 5) -> tuple[float, Tensor]:
    """Seed model and batch sampling separately; return final loss and detached head weights."""
    torch.manual_seed(seed)
    tokenizer, train_data, _ = load_corpus()
    config = TinyGPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=32,
        n_embd=32,
        n_head=2,
        n_layer=1,
    )
    model = TinyGPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    gen = torch.Generator().manual_seed(data_seed)

    last_loss = 0.0
    for _ in range(steps):
        x, y = get_batch(train_data, block_size=32, batch_size=8, generator=gen)
        _, loss = model(x, y)
        assert isinstance(loss, Tensor)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        last_loss = loss.item()
    return last_loss, model.lm_head.weight.detach().clone()


def main() -> None:  # noqa: D103 -- routine entry point or override
    torch.use_deterministic_algorithms(True)
    try:
        loss_a, weights_a = run_tiny_steps(seed=42, data_seed=99)
        loss_b, weights_b = run_tiny_steps(seed=42, data_seed=99)
        # Different batch-sampling order changes weights even with the same init seed.
        loss_c, weights_c = run_tiny_steps(seed=42, data_seed=100)
    finally:
        torch.use_deterministic_algorithms(False)

    same_run_diff = (weights_a - weights_b).abs().max().item()
    diff_data_diff = (weights_a - weights_c).abs().max().item()

    print(
        f"seeded_losses=({loss_a:.6f}, {loss_b:.6f}) max_weight_diff={same_run_diff:.2e}"
    )
    print(
        f"different_batch_order_loss={loss_c:.6f} max_weight_diff={diff_data_diff:.4f}"
    )
    assert torch.equal(weights_a, weights_b)
    assert diff_data_diff > 0.0
    print("OK: reproducibility")


if __name__ == "__main__":
    main()
