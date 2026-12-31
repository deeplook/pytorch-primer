"""Targeted unit and property tests for the PyTorch primer curriculum."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import torch
from _common import CORPUS_PATH, TinyGPT, TinyGPTConfig, load_corpus
from fastapi.testclient import TestClient

EXAMPLES_DIR = Path(__file__).parents[1] / "examples"


def _load_lesson(filename: str) -> ModuleType:
    path = EXAMPLES_DIR / filename
    spec = importlib.util.spec_from_file_location(f"lesson_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_grimm_corpus_round_trip() -> None:
    assert CORPUS_PATH.is_file()
    tokenizer, train_data, val_data = load_corpus()
    assert len(train_data) > 400_000
    assert len(val_data) > 40_000
    sample = "Once upon a time, there was a king."
    assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_tiny_gpt_ml_properties() -> None:
    lesson16 = _load_lesson("16_testing_ml_code.py")
    model: TinyGPT = lesson16.make_toy_gpt()
    lesson16.check_output_contract(model)
    lesson16.check_causality_and_batch_independence(model)
    drop: float = lesson16.check_one_step_decreases_loss(model)
    assert drop > 0.0


def test_fastapi_service_endpoints() -> None:
    lesson22 = _load_lesson("22_serving_fastapi.py")
    client = TestClient(lesson22.create_app(steps=10))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ok = client.post(
        "/generate",
        json={"prompt": "Once ", "max_new_tokens": 12, "temperature": 0.9},
    )
    assert ok.status_code == 200
    assert ok.json()["generated"].startswith("Once ")
    assert len(ok.json()["generated"]) == len("Once ") + 12

    bad = client.post("/generate", json={"prompt": "", "max_new_tokens": 10})
    assert bad.status_code == 422


def test_tiny_gpt_generation_shape() -> None:
    torch.manual_seed(0)
    model = TinyGPT(
        TinyGPTConfig(vocab_size=32, block_size=16, n_embd=16, n_head=2, n_layer=1)
    )
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out = model.generate(
        prompt, max_new_tokens=5, generator=torch.Generator().manual_seed(0)
    )
    assert out.shape == (1, 8)


@pytest.mark.network
def test_real_hf_model_mapping() -> None:
    lesson11 = _load_lesson("11_real_model.py")
    matched: int = lesson11.inspect_mapping(real=True, model_id="sshleifer/tiny-gpt2")
    assert matched == len(lesson11.TENSOR_MAP)
