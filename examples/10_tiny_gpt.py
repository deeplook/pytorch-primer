"""10 — Compare bigram, MLP, and tiny GPT language models on Grimms' Fairy Tales."""

from __future__ import annotations

import argparse
import os

import torch
from _common import TinyGPT, TinyGPTConfig, estimate_loss, get_batch, load_corpus
from torch import Tensor, nn
from torch.nn import functional as F


class BigramLM(nn.Module):
    """Baseline that predicts the next character from the current character only."""

    def __init__(self, vocab_size: int) -> None:  # noqa: D107 -- routine entry point or override
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(  # noqa: D102 -- routine entry point or override
        self, idx: Tensor, targets: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        logits: Tensor = self.table(idx)
        loss: Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


class ContextMLPLM(nn.Module):
    """Fixed-window MLP predicting the next character from the previous window."""

    def __init__(  # noqa: D107 -- routine entry point or override
        self, vocab_size: int, window: int = 4, emb_dim: int = 16, hidden: int = 64
    ) -> None:
        super().__init__()
        self.window = window
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.net = nn.Sequential(
            nn.Linear(window * emb_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, vocab_size),
        )

    def forward(  # noqa: D102 -- routine entry point or override
        self, idx: Tensor, targets: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        batch, seq_len = idx.shape
        padded = F.pad(idx, (self.window - 1, 0), value=0)
        windows = padded.unfold(dimension=1, size=self.window, step=1)
        flat = self.emb(windows).reshape(batch, seq_len, -1)
        logits: Tensor = self.net(flat)
        loss: Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def train_lm(
    model: nn.Module,
    train_data: Tensor,
    val_data: Tensor,
    *,
    block_size: int,
    batch_size: int,
    steps: int,
    lr: float,
    seed: int,
) -> tuple[float, float]:
    """Train a language model for steps AdamW steps and return (start, end) val loss."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    start_val = estimate_loss(model, val_data, block_size, batch_size, eval_batches=12)

    model.train()
    for _ in range(steps):
        x, y = get_batch(train_data, block_size, batch_size, generator=gen)
        _, loss = model(x, y)
        assert isinstance(loss, Tensor)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()

    end_val = estimate_loss(model, val_data, block_size, batch_size, eval_batches=12)
    return start_val, end_val


def run_comparison(steps: int = 600) -> dict[str, float]:
    """Train bigram, MLP, and tiny GPT and return their final validation losses."""
    tokenizer, train_data, val_data = load_corpus()
    block_size = 64
    batch_size = 32

    torch.manual_seed(0)
    bigram = BigramLM(tokenizer.vocab_size)
    _, bigram_val = train_lm(
        bigram,
        train_data,
        val_data,
        block_size=block_size,
        batch_size=batch_size,
        steps=steps,
        lr=3e-2,
        seed=1,
    )

    torch.manual_seed(0)
    mlp = ContextMLPLM(tokenizer.vocab_size, window=4)
    _, mlp_val = train_lm(
        mlp,
        train_data,
        val_data,
        block_size=block_size,
        batch_size=batch_size,
        steps=steps,
        lr=5e-3,
        seed=2,
    )

    torch.manual_seed(0)
    config = TinyGPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_embd=64,
        n_head=4,
        n_layer=2,
    )
    gpt = TinyGPT(config)
    gpt_start, gpt_val = train_lm(
        gpt,
        train_data,
        val_data,
        block_size=block_size,
        batch_size=batch_size,
        steps=steps,
        lr=5e-3,
        seed=3,
    )

    prompt = torch.tensor([tokenizer.encode("Once upon a time")], dtype=torch.long)
    sample_ids = gpt.generate(
        prompt,
        max_new_tokens=120,
        temperature=0.8,
        generator=torch.Generator().manual_seed(42),
    )
    sample = tokenizer.decode(sample_ids[0].tolist()).replace("\n", " ")

    params = sum(p.numel() for p in gpt.parameters())
    print(
        f"corpus_chars={len(train_data) + len(val_data)} vocab={tokenizer.vocab_size}"
    )
    print(f"tiny_gpt_params={params} steps={steps}")
    print(f"val_loss bigram={bigram_val:.3f} mlp={mlp_val:.3f} tiny_gpt={gpt_val:.3f}")
    print(f"tiny_gpt_start_val={gpt_start:.3f} -> end_val={gpt_val:.3f}")
    print(f"sample={sample!r}")

    assert gpt_val < gpt_start
    assert gpt_val < mlp_val < bigram_val
    return {
        "bigram": bigram_val,
        "mlp": mlp_val,
        "tiny_gpt_start": gpt_start,
        "tiny_gpt": gpt_val,
    }


def main() -> None:  # noqa: D103 -- routine entry point or override
    default_steps = int(os.environ.get("TINY_GPT_STEPS", "600"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=default_steps)
    args = parser.parse_args()
    run_comparison(steps=args.steps)
    print("OK: tiny gpt")


if __name__ == "__main__":
    main()
