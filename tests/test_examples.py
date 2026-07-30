"""Smoke-test the reader-facing PyTorch primer examples."""

import subprocess
import sys
from pathlib import Path

EXPECTED_EXAMPLES = [
    "01_tensors.py",
    "02_tensor_operations.py",
    "03_autograd.py",
    "04_modules.py",
    "05_linear_regression.py",
    "06_classification.py",
]
ROOT = Path(__file__).parents[1]
EXAMPLES_DIR = ROOT / "examples"


def test_curriculum_files_exist() -> None:
    actual = sorted(path.name for path in EXAMPLES_DIR.glob("[0-9][0-9]_*.py"))
    assert actual == EXPECTED_EXAMPLES


def test_every_example_runs_cleanly() -> None:
    for filename in EXPECTED_EXAMPLES:
        result = subprocess.run(
            [sys.executable, str(EXAMPLES_DIR / filename)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, (
            f"{filename} failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        assert "OK:" in result.stdout, f"{filename} did not print its success marker"
