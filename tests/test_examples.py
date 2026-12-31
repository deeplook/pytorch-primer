"""Smoke-test the reader-facing PyTorch primer examples."""

import subprocess
import sys
from pathlib import Path

import pytest

EXPECTED_EXAMPLES = [
    "01_tensors.py",
    "02_tensor_operations.py",
    "03_autograd.py",
    "04_modules.py",
    "05_linear_regression.py",
    "06_classification.py",
    "07_embeddings.py",
    "08_attention.py",
    "09_causal_multihead_attention.py",
    "10_tiny_gpt.py",
    "11_real_model.py",
    "12_shape_bugs.py",
    "13_overfit_one_batch.py",
    "14_gradient_checks.py",
    "15_reproducibility.py",
    "16_testing_ml_code.py",
    "17_devices_cpu_mps.py",
    "18_dtypes_and_memory.py",
    "19_quantization.py",
    "20_checkpoints.py",
    "21_compile_and_export.py",
    "22_serving_fastapi.py",
]
ROOT = Path(__file__).parents[1]
EXAMPLES_DIR = ROOT / "examples"


def test_curriculum_files_exist() -> None:
    actual = sorted(path.name for path in EXAMPLES_DIR.glob("[0-9][0-9]_*.py"))
    assert actual == EXPECTED_EXAMPLES


@pytest.mark.parametrize("filename", EXPECTED_EXAMPLES)
def test_every_example_runs_cleanly(filename: str) -> None:
    result = subprocess.run(
        [sys.executable, str(EXAMPLES_DIR / filename)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"{filename} failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    assert "OK:" in result.stdout, f"{filename} did not print its success marker"
