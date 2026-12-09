"""Tiny generated recordings for the tests. The generators live in ``examples/generate.py``; this re-exports them."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from generate import (DT, bv_folder, disk, paced_trace, pulse_signal, sidecar, video_from_trace,  # noqa: E402,F401
                      write_dat, write_log_index, write_raw)
