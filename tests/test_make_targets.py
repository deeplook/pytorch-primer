"""Verify the maintenance runner covers the safe public Makefile targets."""

import importlib.util
from pathlib import Path

path = Path(__file__).parent.parent / "tools" / "check_make_targets.py"
spec = importlib.util.spec_from_file_location("check_make_targets", path)
assert spec is not None and spec.loader is not None
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def test_target_inventory_is_safe_and_non_recursive() -> None:
    assert checker.targets_for_check() == [
        "help",
        "install",
        "format",
        "lint",
        "test",
        "typecheck",
        "run",
        "check-all",
    ]
