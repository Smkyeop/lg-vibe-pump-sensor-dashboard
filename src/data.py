from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


DEFAULT_POSITIVE_LABELS = ("RECOVERING", "BROKEN")


@dataclass(frozen=True)
class DatasetColumns:
    timestamp: str = "timestamp"
    label: str = "machine_status"
    target: str = "target"
    event_id: str = "event_id"


def load_sensor_data(path: str | Path) -> pd.DataFrame:
    """Load and normalize the raw pump sensor data."""
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def add_binary_target(
    df: pd.DataFrame,
    positive_labels: tuple[str, ...] = DEFAULT_POSITIVE_LABELS,
    columns: DatasetColumns = DatasetColumns(),
) -> pd.DataFrame:
    """Add NORMAL vs ABNORMAL target."""
    out = df.copy()
    out[columns.target] = out[columns.label].isin(positive_labels).astype(int)
    return out


def assign_event_ids(
    df: pd.DataFrame,
    columns: DatasetColumns = DatasetColumns(),
) -> pd.DataFrame:
    """Assign contiguous abnormal windows an integer event id."""
    out = df.copy()
    is_positive = out[columns.target].eq(1)
    group_id = is_positive.ne(is_positive.shift(fill_value=False)).cumsum()
    out[columns.event_id] = pd.NA

    event_no = 0
    for _, group in out[is_positive].groupby(group_id[is_positive], sort=True):
        event_no += 1
        out.loc[group.index, columns.event_id] = event_no

    return out


def get_sensor_columns(df: pd.DataFrame) -> list[str]:
    """Return raw sensor feature columns in their original order."""
    return [col for col in df.columns if col.startswith("sensor_")]


def abnormal_event_summary(
    df: pd.DataFrame,
    columns: DatasetColumns = DatasetColumns(),
) -> pd.DataFrame:
    """Summarize event windows for validation and reporting."""
    events = df[df[columns.event_id].notna()].copy()
    if events.empty:
        return pd.DataFrame(
            columns=["event_id", "event_start", "event_end", "duration_minutes", "n_rows"]
        )

    summary = (
        events.groupby(columns.event_id, observed=True)
        .agg(
            event_start=(columns.timestamp, "min"),
            event_end=(columns.timestamp, "max"),
            n_rows=(columns.timestamp, "size"),
        )
        .reset_index()
    )
    summary["duration_minutes"] = (
        summary["event_end"] - summary["event_start"]
    ).dt.total_seconds() / 60 + 1
    return summary


def prepare_modeling_frame(path: str | Path) -> pd.DataFrame:
    """Load data, add binary target, and assign event ids."""
    df = load_sensor_data(path)
    df = add_binary_target(df)
    return assign_event_ids(df)
