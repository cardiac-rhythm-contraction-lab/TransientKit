"""The synthetic study of the tests. The generator lives in ``examples/generate.py``; this re-exports it."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from generate import CONDITIONS, EXPERIMENT, FREQUENCIES, GROUPS, make_study  # noqa: E402,F401
