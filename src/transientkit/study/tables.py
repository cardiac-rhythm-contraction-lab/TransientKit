"""Reading the study's stage tables back exactly.

Stages chain CSV tables. pandas' default float parser can be off in the last
bit, so every table is read with the round-trip parser, and identity columns
stay text.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TEXT_COLUMNS = ("recording_id", "channel", "kind", "analysis_window_id", "protocol", "group", "condition",
                "preparation_id", "session_id", "acquisition_date", "cohort", "dose_scheme")


def read_table(path: Path, **kwargs) -> pd.DataFrame:
    dtype = {column: str for column in TEXT_COLUMNS}
    dtype.update(kwargs.pop("dtype", {}))
    try:
        frame = pd.read_csv(path, low_memory=False, float_precision="round_trip", dtype=dtype, **kwargs)
    except pd.errors.EmptyDataError:  # a table with no rows and no columns
        return pd.DataFrame()
    if "analysis_window_id" in frame:
        frame["analysis_window_id"] = frame.analysis_window_id.fillna("")
    return frame


def write_table(path: Path, frame: pd.DataFrame) -> int:
    frame.to_csv(path, index=False)
    return len(frame)
