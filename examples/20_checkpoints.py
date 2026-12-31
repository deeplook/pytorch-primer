"""20 — Save model, optimizer, config, and sampler RNG state to resume training."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from _common import TinyGPT, TinyGPTConfig, get_batch, load_corpus
from torch import Tensor


def train_steps(
    model: TinyGPT,
    optimizer: torch.optim.Optimizer,
    train_data: Tensor,
    steps: int,
    gen: torch.Generator,
) -> float:
    """Update model and optimizer using the supplied sampler RNG; return the final loss."""
    model.train()
    last_loss = 0.0
    for _ in range(steps):
        x, y = get_batch(train_data, model.config.block_size, 16, generator=gen)
        _, loss = model(x, y)
        assert isinstance(loss, Tensor)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        last_loss = loss.item()
    return last_loss


def main() -> None:  # noqa: D103 -- routine entry point or override
    torch.manual_seed(0)
    tokenizer, train_data, _ = load_corpus()
    config = TinyGPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=32,
        n_embd=32,
        n_head=2,
        n_layer=1,
    )
    model = TinyGPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    gen = torch.Generator().manual_seed(42)

    mid_loss = train_steps(model, optimizer, train_data, steps=10, gen=gen)

    with TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "tiny_gpt_step10.pt"
        torch.save(
            {
                "step": 10,
                "config": asdict(config),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "sampler_rng_state": gen.get_state(),
            },
            ckpt_path,
        )
        ckpt_bytes = ckpt_path.stat().st_size

        # Path A: keep training the original model for 10 more steps.
        cont_loss = train_steps(model, optimizer, train_data, steps=10, gen=gen)

        # Path B: reload into a brand-new model + optimizer and resume from step 10.
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        resumed_config = TinyGPTConfig(**payload["config"])
        resumed_model = TinyGPT(resumed_config)
        resumed_model.load_state_dict(payload["model_state_dict"])
        resumed_opt = torch.optim.AdamW(resumed_model.parameters(), lr=5e-3)
        resumed_opt.load_state_dict(payload["optimizer_state_dict"])

        resumed_gen = torch.Generator()
        resumed_gen.set_state(payload["sampler_rng_state"])
        resumed_loss = train_steps(
            resumed_model, resumed_opt, train_data, steps=10, gen=resumed_gen
        )

    max_diff = max(
        (weight - resumed_model.state_dict()[name]).abs().max().item()
        for name, weight in model.state_dict().items()
    )
    print(f"checkpoint_bytes={ckpt_bytes:,} step10_loss={mid_loss:.4f}")
    print(
        f"continued_loss={cont_loss:.4f} resumed_loss={resumed_loss:.4f} "
        f"max_weight_diff={max_diff:.2e}"
    )
    assert abs(cont_loss - resumed_loss) < 1e-5
    assert max_diff < 1e-5
    print("OK: checkpoints")


if __name__ == "__main__":
    main()
