"""Pytest configuration for the PyTorch primer."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).parents[1] / "examples"
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip download-dependent tests unless the network-test environment flag is enabled."""
    if os.environ.get("PYTORCH_NETWORK_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="network test; enable with make live-test")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)
