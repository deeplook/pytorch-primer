"""17 — Select CPU vs Apple MPS and time identical TinyGPT training steps."""

from __future__ import annotations

import time

import torch
from _common import TinyGPT, TinyGPTConfig, get_batch, load_corpus
from torch import Tensor


def benchmark_device(device_name: str, steps: int = 15) -> tuple[float, float]:
    """Run identical TinyGPT steps on the requested device; return (seconds, last_loss)."""
    device = torch.device(device_name)
    torch.manual_seed(0)
    tokenizer, train_data, _ = load_corpus()
    config = TinyGPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=64,
        n_embd=128,
        n_head=4,
        n_layer=2,
    )
    model = TinyGPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    gen = torch.Generator().manual_seed(0)

    # Warm-up step so one-time kernel setup does not skew the timing.
    x, y = get_batch(train_data, 64, 32, generator=gen, device=device)
    _, warm_loss = model(x, y)
    assert isinstance(warm_loss, Tensor)
    optimizer.zero_grad(set_to_none=True)
    warm_loss.backward()  # type: ignore[no-untyped-call]
    optimizer.step()
    if device.type == "mps":
        torch.mps.synchronize()

    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(steps):
        x, y = get_batch(train_data, 64, 32, generator=gen, device=device)
        _, loss = model(x, y)
        assert isinstance(loss, Tensor)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        last_loss = loss.item()
    if device.type == "mps":
        torch.mps.synchronize()
    return time.perf_counter() - t0, last_loss


def main() -> None:  # noqa: D103 -- routine entry point or override
    cpu_sec, cpu_loss = benchmark_device("cpu")
    print(f"cpu_time={cpu_sec:.3f}s cpu_loss={cpu_loss:.3f}")
    assert cpu_sec > 0 and cpu_loss > 0

    if torch.backends.mps.is_available():
        mps_sec, mps_loss = benchmark_device("mps")
        speedup = cpu_sec / max(mps_sec, 1e-6)
        print(f"mps_time={mps_sec:.3f}s mps_loss={mps_loss:.3f} speedup={speedup:.2f}x")
        assert abs(cpu_loss - mps_loss) < 0.2
    else:
        print("mps=unavailable (skipped)")

    print("OK: devices cpu mps")


if __name__ == "__main__":
    main()
