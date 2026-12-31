"""A saved checkpoint resumes identically in a separate Python process."""

import importlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch


def test_checkpoint_resumes_in_fresh_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lesson = importlib.import_module("20_checkpoints")
    checkpoint = tmp_path / "checkpoint.pt"
    resumed = tmp_path / "resumed.pt"
    original_save = torch.save
    original_train = lesson.train_steps
    expected: dict[str, torch.Tensor] = {}
    calls = 0

    def capture_save(payload: Any, path: Any) -> None:
        original_save(payload, path)
        shutil.copyfile(path, checkpoint)

    def capture_train(*args: Any, **kwargs: Any) -> float:
        nonlocal calls
        loss: float = original_train(*args, **kwargs)
        calls += 1
        if calls == 2:
            expected.update(
                {name: value.clone() for name, value in args[0].state_dict().items()}
            )
        return loss

    monkeypatch.setattr(torch, "save", capture_save)
    monkeypatch.setattr(lesson, "train_steps", capture_train)
    lesson.main()

    script = """
import importlib
import sys
import torch
sys.path.insert(0, 'examples')
from _common import TinyGPT, TinyGPTConfig, load_corpus
lesson = importlib.import_module('20_checkpoints')
payload = torch.load(sys.argv[1], weights_only=True)
model = TinyGPT(TinyGPTConfig(**payload['config']))
model.load_state_dict(payload['model_state_dict'])
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
optimizer.load_state_dict(payload['optimizer_state_dict'])
gen = torch.Generator()
gen.set_state(payload['sampler_rng_state'])
_, data, _ = load_corpus()
lesson.train_steps(model, optimizer, data, steps=10, gen=gen)
torch.save(model.state_dict(), sys.argv[2])
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(checkpoint), str(resumed)],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    actual = torch.load(resumed, weights_only=True)
    assert expected.keys() == actual.keys()
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, rtol=0, atol=0)
