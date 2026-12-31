"""Check the import used by the documented Uvicorn command in a fresh process."""

import os
import subprocess
import sys
from pathlib import Path


def test_documented_uvicorn_app_import() -> None:
    root = Path(__file__).parents[1]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, 'examples'); "
                "from uvicorn.importer import import_from_string; "
                "factory = import_from_string('22_serving_fastapi:create_app'); "
                "assert factory(steps=0).title == 'TinyGPT Primer Service'"
            ),
        ],
        cwd=root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
