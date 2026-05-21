from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


@dataclass(frozen=True)
class SplitColumns:
    timestamp: str = "timestamp"
    target: str = "target"
    event_id: str = "event_id"


def august_false_alarm_mask(
    df: pd.DataFrame,
    columns: SplitColumns = SplitColumns(),
) -> pd.Series:
    """Return mask for the August normal-only false alarm test period."""
    ts = df[columns.timestamp]
    return ts.dt.to_period("M").astype(str).eq("2018-08")


def modeling_pool_mask(
    df: pd.DataFrame,
    columns: SplitColumns = SplitColumns(),
) -> pd.Series:
    """Return rows eligible for CV model selection."""
    return ~august_false_alarm_mask(df, columns)


def stratified_oof_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    columns: SplitColumns = SplitColumns(),
) -> list[dict[str, np.ndarray | str | int | None]]:
    """Standard 5-fold stratified OOF splits on the non-August modeling pool."""
    pool_idx = df.index[modeling_pool_mask(df, columns)].to_numpy()
    y = df.loc[pool_idx, columns.target].to_numpy()
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    splits: list[dict[str, np.ndarray | str | int | None]] = []
    for fold, (train_pos, val_pos) in enumerate(splitter.split(pool_idx, y)):
        splits.append(
            {
                "protocol": "stratified_oof",
                "fold": fold,
                "event_id": None,
                "train_idx": pool_idx[train_pos],
                "val_idx": pool_idx[val_pos],
            }
        )
    return splits


def event_aware_splits(
    df: pd.DataFrame,
    pre_event_hours: int = 24,
    post_event_hours: int = 6,
    max_folds: int = 5,
    min_train_rows: int = 24 * 60,
    columns: SplitColumns = SplitColumns(),
) -> list[dict[str, np.ndarray | str | int | None]]:
    """Create expanding-window event-aware validation splits.

    Each validation fold contains one abnormal event and a surrounding normal window.
    Training rows must occur before the validation window starts, which avoids using
    future behavior to validate an earlier event.
    """
    pool = df[modeling_pool_mask(df, columns)]
    event_ids = [
        int(event_id)
        for event_id in pool.loc[pool[columns.event_id].notna(), columns.event_id]
        .drop_duplicates()
        .tolist()
    ]
    selected_events = event_ids[-max_folds:]

    splits: list[dict[str, np.ndarray | str | int | None]] = []
    for fold, event_id in enumerate(selected_events):
        event_rows = pool[pool[columns.event_id].eq(event_id)]
        if event_rows.empty:
            continue

        event_start = event_rows[columns.timestamp].min()
        event_end = event_rows[columns.timestamp].max()
        val_start = event_start - pd.Timedelta(hours=pre_event_hours)
        val_end = event_end + pd.Timedelta(hours=post_event_hours)

        train_mask = (
            modeling_pool_mask(df, columns)
            & df[columns.timestamp].lt(val_start)
        )
        val_mask = (
            modeling_pool_mask(df, columns)
            & df[columns.timestamp].between(val_start, val_end, inclusive="both")
        )

        train_idx = df.index[train_mask].to_numpy()
        val_idx = df.index[val_mask].to_numpy()
        if len(train_idx) < min_train_rows or df.loc[val_idx, columns.target].sum() == 0:
            continue

        splits.append(
            {
                "protocol": "event_aware",
                "fold": len(splits),
                "event_id": event_id,
                "train_idx": train_idx,
                "val_idx": val_idx,
            }
        )

    return splits


def august_false_alarm_split(
    df: pd.DataFrame,
    columns: SplitColumns = SplitColumns(),
) -> dict[str, np.ndarray | str | int | None]:
    """Use all non-August data for training and August for false alarm testing."""
    return {
        "protocol": "august_false_alarm_test",
        "fold": 0,
        "event_id": None,
        "train_idx": df.index[modeling_pool_mask(df, columns)].to_numpy(),
        "val_idx": df.index[august_false_alarm_mask(df, columns)].to_numpy(),
    }
