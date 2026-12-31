"""Shared corpus and tiny character-level GPT helpers for the PyTorch primer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "grimm.txt"


class CharTokenizer:
    """Minimal character-level vocabulary built directly from a text corpus."""

    def __init__(self, text: str) -> None:
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self._stoi = {ch: i for i, ch in enumerate(self.chars)}
        self._itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        """Map known characters to token IDs, silently skipping out-of-vocabulary characters."""
        return [self._stoi[ch] for ch in text if ch in self._stoi]

    def decode(self, ids: list[int]) -> str:
        """Map token IDs back to text; unknown IDs raise KeyError."""
        return "".join(self._itos[i] for i in ids)


def load_corpus(
    path: Path = CORPUS_PATH,
    val_fraction: float = 0.1,
) -> tuple[CharTokenizer, Tensor, Tensor]:
    """Load Grimms' Fairy Tales and return (tokenizer, train_ids, val_ids)."""
    text = path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = int(len(data) * (1.0 - val_fraction))
    return tokenizer, data[:split], data[split:]


def get_batch(
    data: Tensor,
    block_size: int,
    batch_size: int,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Sample a batch of (input, next-token target) sequences."""
    max_start = len(data) - block_size
    if max_start <= 0:
        raise ValueError("data must contain at least block_size + 1 tokens")
    offsets = torch.randint(0, max_start, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + block_size] for i in offsets])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in offsets])
    return x.to(device), y.to(device)


@dataclass(frozen=True)
class TinyGPTConfig:
    """Hyperparameters for the toy decoder-only transformer."""

    vocab_size: int
    block_size: int = 64
    n_embd: int = 64
    n_head: int = 4
    n_layer: int = 2
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch's fused SDPA kernel."""

    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, channels = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(channels, dim=-1)
        q = q.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, channels)
        result: Tensor = self.c_proj(out)
        return result


class FeedForward(nn.Module):
    """Position-wise MLP block with GELU activation."""

    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
        )

    def forward(self, x: Tensor) -> Tensor:
        result: Tensor = self.net(x)
        return result


class TransformerBlock(nn.Module):
    """Pre-norm decoder block: LayerNorm -> Attention -> LayerNorm -> MLP."""

    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = FeedForward(config)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class TinyGPT(nn.Module):
    """Small decoder-only language model reused across the primer tracks."""

    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(
        self, idx: Tensor, targets: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        _, seq_len = idx.shape
        assert seq_len <= self.config.block_size
        positions = torch.arange(seq_len, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits: Tensor = self.lm_head(x)
        loss: Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Sample token IDs after a (batch, sequence) prompt; return prompt plus continuation."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    data: Tensor,
    block_size: int,
    batch_size: int,
    eval_batches: int = 20,
    seed: int = 123,
    device: torch.device | str = "cpu",
) -> float:
    """Estimate average cross-entropy loss over fixed random batches."""
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(eval_batches):
        x, y = get_batch(data, block_size, batch_size, generator=gen, device=device)
        _, loss = model(x, y)
        assert isinstance(loss, Tensor)
        total += loss.item()
    if was_training:
        model.train()
    return total / eval_batches
