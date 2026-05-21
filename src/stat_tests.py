from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon


def paired_wilcoxon(
    results: pd.DataFrame,
    baseline_experiment_id: str,
    candidate_experiment_id: str,
    metric_name: str,
) -> dict[str, float | str]:
    """Compare fold-level metrics between two experiments."""
    cols = ["protocol", "fold", "metric_value"]
    baseline = (
        results[
            (results["experiment_id"] == baseline_experiment_id)
            & (results["metric_name"] == metric_name)
        ][cols]
        .rename(columns={"metric_value": "baseline"})
    )
    candidate = (
        results[
            (results["experiment_id"] == candidate_experiment_id)
            & (results["metric_name"] == metric_name)
        ][cols]
        .rename(columns={"metric_value": "candidate"})
    )
    paired = baseline.merge(candidate, on=["protocol", "fold"]).dropna()
    if len(paired) < 2:
        return {
            "test": "wilcoxon_signed_rank",
            "metric_name": metric_name,
            "p_value": np.nan,
            "effect_size": np.nan,
            "n_pairs": float(len(paired)),
        }

    diff = paired["candidate"] - paired["baseline"]
    stat = wilcoxon(diff).pvalue if not np.allclose(diff, 0) else 1.0
    return {
        "test": "wilcoxon_signed_rank",
        "metric_name": metric_name,
        "p_value": float(stat),
        "effect_size": float(diff.mean()),
        "n_pairs": float(len(paired)),
    }


def mcnemar_exact(
    baseline_correct: np.ndarray,
    candidate_correct: np.ndarray,
) -> dict[str, float | str]:
    """Exact McNemar test implemented with scipy's binomial test."""
    b = int(np.sum(baseline_correct & ~candidate_correct))
    c = int(np.sum(~baseline_correct & candidate_correct))
    n = b + c
    p_value = binomtest(min(b, c), n=n, p=0.5).pvalue if n else 1.0
    return {
        "test": "mcnemar_exact",
        "baseline_only_correct": float(b),
        "candidate_only_correct": float(c),
        "p_value": float(min(p_value, 1.0)),
    }


def bootstrap_mean_ci(
    values: np.ndarray,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, float]:
    """Bootstrap confidence interval for a mean metric."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return {"mean": np.nan, "ci_low": np.nan, "ci_high": np.nan}

    rng = np.random.default_rng(random_state)
    boot = [
        np.mean(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_bootstrap)
    ]
    alpha = 1 - confidence_level
    return {
        "mean": float(np.mean(values)),
        "ci_low": float(np.quantile(boot, alpha / 2)),
        "ci_high": float(np.quantile(boot, 1 - alpha / 2)),
    }


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Return Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.empty_like(ranked)
    n = len(p)
    prev = math.inf
    for i in range(n - 1, -1, -1):
        value = ranked[i] * n / (i + 1)
        prev = min(prev, value)
        adjusted[i] = min(prev, 1.0)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out.tolist()


def holm_correction(p_values: list[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.empty_like(ranked)
    n = len(p)
    prev = 0.0
    for i, value in enumerate(ranked):
        corrected = (n - i) * value
        prev = max(prev, corrected)
        adjusted[i] = min(prev, 1.0)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out.tolist()
