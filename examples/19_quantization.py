"""19 — Apply dynamic int8 quantization to Linear layers and measure size vs drift."""

import io
import warnings

import torch
from _common import TinyGPT, TinyGPTConfig, estimate_loss, load_corpus
from torch import nn


def select_qengine() -> str:
    """Select an available CPU quantization backend globally or raise RuntimeError."""
    engines = torch.backends.quantized.supported_engines
    for preferred in ("qnnpack", "fbgemm"):
        if preferred in engines:
            torch.backends.quantized.engine = preferred
            return preferred
    raise RuntimeError(f"No supported CPU quantization engine in {engines}")


def serialized_size(model: nn.Module) -> int:
    """Return the byte size of an in-memory serialized model state dictionary."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell()


def main() -> None:  # noqa: D103 -- routine entry point or override
    engine = select_qengine()
    torch.manual_seed(0)
    tokenizer, _, val_data = load_corpus()
    config = TinyGPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=64,
        n_embd=128,
        n_head=4,
        n_layer=2,
    )
    fp32_model = TinyGPT(config).eval()

    # PyTorch is migrating eager quantization to torchao; suppress deprecation noise here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        int8_model = torch.ao.quantization.quantize_dynamic(  # type: ignore[no-untyped-call]
            fp32_model, {nn.Linear}, dtype=torch.qint8
        )

    fp32_bytes = serialized_size(fp32_model)
    int8_bytes = serialized_size(int8_model)
    fp32_loss = estimate_loss(fp32_model, val_data, 64, 16, eval_batches=6, seed=0)
    int8_loss = estimate_loss(int8_model, val_data, 64, 16, eval_batches=6, seed=0)
    ratio = fp32_bytes / max(int8_bytes, 1)

    print(
        f"engine={engine} fp32_bytes={fp32_bytes:,} int8_bytes={int8_bytes:,} ratio={ratio:.2f}x"
    )
    print(
        f"val_loss fp32={fp32_loss:.4f} int8={int8_loss:.4f} drift={abs(fp32_loss - int8_loss):.4f}"
    )
    assert int8_bytes < fp32_bytes
    assert abs(fp32_loss - int8_loss) < 0.1
    print("OK: quantization")


if __name__ == "__main__":
    main()
