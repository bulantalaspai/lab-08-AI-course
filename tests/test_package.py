"""The package imports and runs as ``python -m shoplearn``."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_package_imports():
    import lab08_core  # noqa: F401
    import shoplearn.learners  # noqa: F401


def test_module_runs_with_help():
    result = subprocess.run([sys.executable, "-m", "shoplearn", "--help"],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0
    assert "shoplearn" in result.stdout
