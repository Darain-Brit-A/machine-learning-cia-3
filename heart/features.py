"""Feature engineering shared by training and serving, so the two cannot drift."""

from datetime import datetime, timedelta

import pandas as pd

from .config import FEATURES, HISTORY_MINUTES, HISTORY_SOURCES


def add_history(frame: pd.DataFrame, group: str = "patient_id") -> pd.DataFrame:
    """Add trailing per-patient averages over the last HISTORY_MINUTES.

    The window is a span of time, not a count of readings, so that a device posting every
    few seconds is averaged over the same period as the training data. Only the current and
    earlier readings are used. Missing values are skipped by the average.
    """
    frame = frame.sort_values([group, "timestamp"], kind="stable").reset_index(drop=True)
    times = pd.to_datetime(frame["timestamp"], format="ISO8601")
    window = f"{HISTORY_MINUTES}min"
    for name in HISTORY_SOURCES:
        series = pd.Series(frame[name].to_numpy(dtype=float), index=times)
        rolled = series.groupby(frame[group].to_numpy(), sort=False).rolling(window, min_periods=1)
        frame[f"{name}_avg"] = rolled.mean().to_numpy()
    return frame


def window_start(timestamp: datetime) -> datetime:
    """Readings after this moment (up to `timestamp`) belong to its history window."""
    return timestamp - timedelta(minutes=HISTORY_MINUTES)


def build_row(reading: dict, earlier: list[dict], features: list[str] = FEATURES) -> pd.DataFrame:
    """Feature row for one reading.

    `earlier` holds the same patient's previous readings inside the history window.
    """
    window = [*earlier, reading]
    row = {name: reading.get(name) for name in FEATURES}
    for name in HISTORY_SOURCES:
        values = [r[name] for r in window if r.get(name) is not None]
        row[f"{name}_avg"] = sum(values) / len(values) if values else None
    return pd.DataFrame([row], columns=features, dtype=float)
