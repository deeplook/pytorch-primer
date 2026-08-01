"""Execute PyTorch primer's safe public Makefile targets."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def targets_for_check() -> list[str]:
    return [
        "help",
        "install",
        "format",
        "lint",
        "test",
        "typecheck",
        "run",
        "check-all",
    ]


def main() -> None:
    for target in targets_for_check():
        print(f"\n== make {target} ==", flush=True)
        subprocess.run(["make", target], cwd=ROOT, check=True)
    print("\nOK: every safe Makefile target completed")


if __name__ == "__main__":
    main()
