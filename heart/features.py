"""Feature engineering shared by training and serving, so the two cannot drift."""

import pandas as pd

from .config import FEATURES, HISTORY_SOURCES, HISTORY_WINDOW


def add_history(frame: pd.DataFrame, group: str = "patient_id") -> pd.DataFrame:
    """Add trailing per-patient averages. Rows are ordered by timestamp first.

    Only the current and earlier readings are used, so there is no look-ahead.
    Missing values are skipped by the average.
    """
    frame = frame.sort_values([group, "timestamp"], kind="stable").reset_index(drop=True)
    for name in HISTORY_SOURCES:
        values = frame[name].astype(float)
        frame[f"{name}_avg"] = values.groupby(frame[group]).transform(
            lambda s: s.rolling(HISTORY_WINDOW, min_periods=1).mean()
        )
    return frame


def build_row(reading: dict, earlier: list[dict]) -> pd.DataFrame:
    """Feature row for one reading, given earlier readings of the same patient (oldest first)."""
    window = [*earlier[-(HISTORY_WINDOW - 1):], reading]
    row = {name: reading.get(name) for name in FEATURES}
    for name in HISTORY_SOURCES:
        values = [r[name] for r in window if r.get(name) is not None]
        row[f"{name}_avg"] = sum(values) / len(values) if values else None
    return pd.DataFrame([row], columns=FEATURES, dtype=float)
