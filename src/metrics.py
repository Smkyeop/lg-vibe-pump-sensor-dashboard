from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    policy: str = "maximize_f1",
) -> float:
    """Choose a threshold from validation/OOF predictions."""
    if len(np.unique(y_true)) < 2:
        return 0.5

    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    if len(thresholds) == 0:
        return 0.5

    precision = precision[:-1]
    recall = recall[:-1]

    if policy == "maximize_recall_precision_at_least_0_30":
        valid = precision >= 0.30
        if valid.any():
            return float(thresholds[valid][np.argmax(recall[valid])])
    elif policy == "maximize_precision_recall_at_least_0_80":
        valid = recall >= 0.80
        if valid.any():
            return float(thresholds[valid][np.argmax(precision[valid])])

    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.nanargmax(f1)])


def classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute robust binary-classification metrics."""
    y_pred = (y_proba >= threshold).astype(int)
    has_both_classes = len(np.unique(y_true)) == 2

    metrics = {
        "threshold": float(threshold),
        "positive_rate": float(np.mean(y_true)),
        "predicted_positive_rate": float(np.mean(y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_abnormal": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred))
        if has_both_classes
        else np.nan,
        "pr_auc": float(average_precision_score(y_true, y_proba))
        if has_both_classes
        else np.nan,
        "roc_auc": float(roc_auc_score(y_true, y_proba))
        if has_both_classes
        else np.nan,
        "brier_score": float(brier_score_loss(y_true, y_proba)),
    }

    labels = [0, 1]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
    metrics.update(
        {
            "tn": float(tn),
            "fp": float(fp),
            "fn": float(fn),
            "tp": float(tp),
            "specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
        }
    )
    return metrics


def metric_rows(
    metrics: dict[str, float],
    experiment_meta: dict[str, object],
) -> list[dict[str, object]]:
    """Convert a metric dict into long-form report rows."""
    return [
        {
            **experiment_meta,
            "metric_name": name,
            "metric_value": value,
        }
        for name, value in metrics.items()
    ]


def event_level_metrics(
    predictions: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    """Summarize event detection performance from timestamp-level predictions."""
    event_rows = predictions[predictions["event_id"].notna()].copy()
    if event_rows.empty:
        return pd.DataFrame(
            columns=[
                "event_id",
                "event_start",
                "event_end",
                "detected",
                "time_to_detection_minutes",
                "max_score_before_event",
            ]
        )

    rows = []
    for event_id, group in event_rows.groupby("event_id", observed=True):
        event_start = group.loc[group["y_true"].eq(1), "timestamp"].min()
        event_end = group.loc[group["y_true"].eq(1), "timestamp"].max()
        detected_rows = group[group["y_proba"].ge(threshold)]
        first_detection = detected_rows["timestamp"].min() if not detected_rows.empty else pd.NaT
        before_event = group[group["timestamp"].lt(event_start)]
        rows.append(
            {
                "event_id": int(event_id),
                "event_start": event_start,
                "event_end": event_end,
                "detected": bool(pd.notna(first_detection)),
                "time_to_detection_minutes": (
                    (first_detection - event_start).total_seconds() / 60
                    if pd.notna(first_detection)
                    else np.nan
                ),
                "max_score_before_event": float(before_event["y_proba"].max())
                if not before_event.empty
                else np.nan,
            }
        )
    return pd.DataFrame(rows)
