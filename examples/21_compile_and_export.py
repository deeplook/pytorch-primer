"""21 — Measure torch.compile speed-up and capture a static graph with torch.export."""

from __future__ import annotations

import time

import torch
from _common import TinyGPT, TinyGPTConfig
from torch import Tensor, nn


class LogitsOnly(nn.Module):
    """Thin wrapper returning a single Tensor so export/compile see a clean signature."""

    def __init__(self, model: TinyGPT) -> None:  # noqa: D107 -- routine entry point or override
        super().__init__()
        self.model = model

    def forward(self, idx: Tensor) -> Tensor:  # noqa: D102 -- routine entry point or override
        logits: Tensor
        logits, _ = self.model(idx)
        return logits


def time_forward(fn: nn.Module, idx: Tensor, runs: int = 20) -> float:
    """Return total wall-clock seconds for repeated forward calls with gradients disabled."""
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(runs):
            fn(idx)
        return time.perf_counter() - t0


def main() -> None:  # noqa: D103 -- routine entry point or override
    torch.manual_seed(0)
    config = TinyGPTConfig(vocab_size=74, block_size=32, n_embd=64, n_head=4, n_layer=2)
    eager = LogitsOnly(TinyGPT(config)).eval()
    idx = torch.randint(0, config.vocab_size, (4, 32))

    with torch.no_grad():
        ref: Tensor = eager(idx)
    eager_sec = time_forward(eager, idx)
    print(f"eager_time={eager_sec:.3f}s output_shape={tuple(ref.shape)}")

    # 1. torch.compile (skip gracefully on platforms where inductor/dynamo is unsupported).
    try:
        compiled = torch.compile(eager)
        with torch.no_grad():
            compiled_out: Tensor = compiled(idx)  # warm-up + compile
        assert torch.allclose(ref, compiled_out, atol=1e-4)
        compiled_sec = time_forward(compiled, idx)  # type: ignore[arg-type]
        speedup = eager_sec / max(compiled_sec, 1e-6)
        print(f"compiled_time={compiled_sec:.3f}s speedup={speedup:.2f}x")
    except (RuntimeError, NotImplementedError) as exc:  # pragma: no cover
        print(f"compile=skipped ({type(exc).__name__}: {exc})")

    # 2. torch.export captures an ATen graph suitable for ahead-of-time deployment.
    exported = torch.export.export(eager, (idx,))
    with torch.no_grad():
        exported_out: Tensor = exported.module()(idx)
    max_diff = (ref - exported_out).abs().max().item()
    num_nodes = len(list(exported.graph.nodes))
    print(f"exported_nodes={num_nodes} max_diff={max_diff:.2e}")
    assert torch.allclose(ref, exported_out, atol=1e-4)
    print("OK: compile and export")


if __name__ == "__main__":
    main()
