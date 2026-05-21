from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from .stat_tests import benjamini_hochberg, holm_correction, mcnemar_exact


REPORT_DIR = Path("reports")
PRIMARY_METRICS = ["pr_auc", "f1_abnormal", "recall", "precision", "balanced_accuracy"]
STAT_PROTOCOLS = ["event_aware", "stratified_oof"]


def load_reports(report_dir: Path = REPORT_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics = pd.read_csv(report_dir / "experiment_results.csv")
    oof = pd.read_parquet(report_dir / "oof_predictions.parquet")
    august = pd.read_parquet(report_dir / "august_false_alarm_predictions.parquet")
    return metrics, oof, august


def leaderboard(metrics: pd.DataFrame) -> pd.DataFrame:
    id_cols = [
        "experiment_id",
        "protocol",
        "model_name",
        "preprocessing_variant",
        "outlier_variant",
        "feature_variant",
        "imbalance_variant",
    ]
    return (
        metrics.pivot_table(
            index=id_cols,
            columns="metric_name",
            values="metric_value",
            aggfunc="mean",
        )
        .reset_index()
    )


def select_reference_models(lb: pd.DataFrame) -> dict[str, str]:
    event_lb = lb[lb["protocol"].eq("event_aware")].copy()
    if event_lb.empty:
        event_lb = lb.copy()

    references: dict[str, str] = {}
    dummy = event_lb[event_lb["model_name"].eq("dummy_classifier")]
    if not dummy.empty:
        references["dummy_baseline"] = str(dummy.iloc[0]["experiment_id"])

    classical = event_lb[~event_lb["model_name"].isin(["dummy_classifier", "lightgbm", "xgboost"])]
    if not classical.empty:
        classical = classical.sort_values(
            [col for col in ["pr_auc", "f1_abnormal", "recall"] if col in classical],
            ascending=False,
            na_position="last",
        )
        references["best_classical_baseline"] = str(classical.iloc[0]["experiment_id"])

    if "best_classical_baseline" not in references and "dummy_baseline" in references:
        references["best_classical_baseline"] = references["dummy_baseline"]
    return references


def select_candidates(lb: pd.DataFrame, references: dict[str, str], top_n: int = 3) -> list[str]:
    event_lb = lb[lb["protocol"].eq("event_aware")].copy()
    if event_lb.empty:
        event_lb = lb.copy()
    excluded = set(references.values())
    candidates = (
        event_lb[~event_lb["experiment_id"].isin(excluded)]
        .sort_values(
            [col for col in ["pr_auc", "f1_abnormal", "recall"] if col in event_lb],
            ascending=False,
            na_position="last",
        )["experiment_id"]
        .drop_duplicates()
        .head(top_n)
        .tolist()
    )
    return [str(candidate) for candidate in candidates]


def experiment_meta(lb: pd.DataFrame, experiment_id: str) -> dict[str, object]:
    rows = lb[lb["experiment_id"].eq(experiment_id)]
    if rows.empty:
        return {}
    row = rows.iloc[0]
    return {
        "model_name": row.get("model_name"),
        "preprocessing_variant": row.get("preprocessing_variant"),
        "feature_variant": row.get("feature_variant"),
        "imbalance_variant": row.get("imbalance_variant"),
    }


def paired_fold_tests(
    metrics: pd.DataFrame,
    lb: pd.DataFrame,
    references: dict[str, str],
    candidates: list[str],
) -> pd.DataFrame:
    rows = []
    for reference_name, baseline_id in references.items():
        for candidate_id in candidates:
            for protocol in STAT_PROTOCOLS:
                for metric_name in PRIMARY_METRICS:
                    base = metrics[
                        (metrics["experiment_id"].eq(baseline_id))
                        & (metrics["protocol"].eq(protocol))
                        & (metrics["metric_name"].eq(metric_name))
                    ][["fold", "metric_value"]].rename(columns={"metric_value": "baseline"})
                    cand = metrics[
                        (metrics["experiment_id"].eq(candidate_id))
                        & (metrics["protocol"].eq(protocol))
                        & (metrics["metric_name"].eq(metric_name))
                    ][["fold", "metric_value"]].rename(columns={"metric_value": "candidate"})
                    paired = base.merge(cand, on="fold").dropna()
                    if len(paired) < 2:
                        continue
                    diff = paired["candidate"] - paired["baseline"]
                    p_value = 1.0 if np.allclose(diff, 0) else wilcoxon(diff).pvalue
                    rows.append(
                        {
                            "test_family": "paired_fold_metric",
                            "test": "wilcoxon_signed_rank",
                            "reference_name": reference_name,
                            "baseline_experiment_id": baseline_id,
                            "candidate_experiment_id": candidate_id,
                            "protocol": protocol,
                            "metric_name": metric_name,
                            "n_pairs": len(paired),
                            "baseline_mean": paired["baseline"].mean(),
                            "candidate_mean": paired["candidate"].mean(),
                            "mean_delta": diff.mean(),
                            "p_value": p_value,
                            **{
                                f"candidate_{key}": value
                                for key, value in experiment_meta(lb, candidate_id).items()
                            },
                        }
                    )
    return pd.DataFrame(rows)


def metric_from_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, metric: str) -> float:
    if metric == "pr_auc":
        if len(np.unique(y_true)) < 2:
            return np.nan
        return float(average_precision_score(y_true, y_proba))
    if metric == "f1_abnormal":
        return float(f1_score(y_true, y_pred, zero_division=0))
    if metric == "recall":
        return float(recall_score(y_true, y_pred, zero_division=0))
    if metric == "precision":
        return float(precision_score(y_true, y_pred, zero_division=0))
    if metric == "balanced_accuracy":
        if len(np.unique(y_true)) < 2:
            return np.nan
        return float(balanced_accuracy_score(y_true, y_pred))
    raise ValueError(metric)


def bootstrap_delta_ci(
    base: pd.DataFrame,
    cand: pd.DataFrame,
    metric: str,
    n_bootstrap: int,
    random_state: int,
    max_rows: int,
) -> dict[str, float]:
    merged = base.merge(
        cand,
        on=["protocol", "timestamp"],
        suffixes=("_baseline", "_candidate"),
    ).dropna(subset=["y_true_baseline", "y_proba_baseline", "y_proba_candidate"])
    if len(merged) < 100:
        return {"mean_delta": np.nan, "ci_low": np.nan, "ci_high": np.nan}

    if len(merged) > max_rows:
        merged = merged.sample(max_rows, random_state=random_state)

    y_true = merged["y_true_baseline"].to_numpy()
    base_pred = merged["y_pred_baseline"].to_numpy()
    cand_pred = merged["y_pred_candidate"].to_numpy()
    base_proba = merged["y_proba_baseline"].to_numpy()
    cand_proba = merged["y_proba_candidate"].to_numpy()

    point_delta = metric_from_predictions(y_true, cand_pred, cand_proba, metric) - metric_from_predictions(
        y_true, base_pred, base_proba, metric
    )

    rng = np.random.default_rng(random_state)
    deltas = []
    n = len(merged)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2 and metric in {"pr_auc", "balanced_accuracy"}:
            continue
        deltas.append(
            metric_from_predictions(y_true[idx], cand_pred[idx], cand_proba[idx], metric)
            - metric_from_predictions(y_true[idx], base_pred[idx], base_proba[idx], metric)
        )
    if not deltas:
        return {"mean_delta": point_delta, "ci_low": np.nan, "ci_high": np.nan}
    return {
        "mean_delta": float(point_delta),
        "ci_low": float(np.quantile(deltas, 0.025)),
        "ci_high": float(np.quantile(deltas, 0.975)),
    }


def oof_prediction_tests(
    oof: pd.DataFrame,
    lb: pd.DataFrame,
    references: dict[str, str],
    candidates: list[str],
    n_bootstrap: int,
    random_state: int,
    max_bootstrap_rows: int,
) -> pd.DataFrame:
    rows = []
    for reference_name, baseline_id in references.items():
        for candidate_id in candidates:
            for protocol in STAT_PROTOCOLS:
                base = oof[(oof["experiment_id"].eq(baseline_id)) & (oof["protocol"].eq(protocol))]
                cand = oof[(oof["experiment_id"].eq(candidate_id)) & (oof["protocol"].eq(protocol))]
                if base.empty or cand.empty:
                    continue

                merged = base.merge(
                    cand,
                    on=["protocol", "timestamp"],
                    suffixes=("_baseline", "_candidate"),
                )
                if len(merged) >= 2:
                    mcnemar = mcnemar_exact(
                        merged["y_true_baseline"].eq(merged["y_pred_baseline"]).to_numpy(),
                        merged["y_true_candidate"].eq(merged["y_pred_candidate"]).to_numpy(),
                    )
                    rows.append(
                        {
                            "test_family": "paired_prediction_error",
                            "test": "mcnemar_exact",
                            "reference_name": reference_name,
                            "baseline_experiment_id": baseline_id,
                            "candidate_experiment_id": candidate_id,
                            "protocol": protocol,
                            "metric_name": "classification_error_pattern",
                            "n_pairs": len(merged),
                            "baseline_mean": np.nan,
                            "candidate_mean": np.nan,
                            "mean_delta": mcnemar["candidate_only_correct"]
                            - mcnemar["baseline_only_correct"],
                            "p_value": mcnemar["p_value"],
                            "baseline_only_correct": mcnemar["baseline_only_correct"],
                            "candidate_only_correct": mcnemar["candidate_only_correct"],
                            **{
                                f"candidate_{key}": value
                                for key, value in experiment_meta(lb, candidate_id).items()
                            },
                        }
                    )

                for metric_name in ["pr_auc", "f1_abnormal", "recall", "precision"]:
                    ci = bootstrap_delta_ci(
                        base,
                        cand,
                        metric_name,
                        n_bootstrap=n_bootstrap,
                        random_state=random_state,
                        max_rows=max_bootstrap_rows,
                    )
                    rows.append(
                        {
                            "test_family": "oof_bootstrap_delta",
                            "test": "stratified_bootstrap_ci",
                            "reference_name": reference_name,
                            "baseline_experiment_id": baseline_id,
                            "candidate_experiment_id": candidate_id,
                            "protocol": protocol,
                            "metric_name": metric_name,
                            "n_pairs": len(base),
                            "baseline_mean": np.nan,
                            "candidate_mean": np.nan,
                            "mean_delta": ci["mean_delta"],
                            "ci_low": ci["ci_low"],
                            "ci_high": ci["ci_high"],
                            "p_value": np.nan,
                            **{
                                f"candidate_{key}": value
                                for key, value in experiment_meta(lb, candidate_id).items()
                            },
                        }
                    )
    return pd.DataFrame(rows)


def august_false_alarm_tests(
    august: pd.DataFrame,
    lb: pd.DataFrame,
    references: dict[str, str],
    candidates: list[str],
) -> pd.DataFrame:
    rows = []
    for reference_name, baseline_id in references.items():
        base = august[august["experiment_id"].eq(baseline_id)]
        if base.empty:
            continue
        base_rate = base["y_pred"].mean()
        for candidate_id in candidates:
            cand = august[august["experiment_id"].eq(candidate_id)]
            if cand.empty:
                continue
            cand_rate = cand["y_pred"].mean()
            rows.append(
                {
                    "test_family": "normal_only_false_alarm",
                    "test": "rate_difference",
                    "reference_name": reference_name,
                    "baseline_experiment_id": baseline_id,
                    "candidate_experiment_id": candidate_id,
                    "protocol": "august_false_alarm_test",
                    "metric_name": "false_alarm_rate",
                    "n_pairs": len(cand),
                    "baseline_mean": base_rate,
                    "candidate_mean": cand_rate,
                    "mean_delta": cand_rate - base_rate,
                    "p_value": np.nan,
                    **{
                        f"candidate_{key}": value
                        for key, value in experiment_meta(lb, candidate_id).items()
                    },
                }
            )
    return pd.DataFrame(rows)


def add_adjusted_p_values(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return results
    out = results.copy()
    out["adjusted_p_value_holm"] = np.nan
    out["adjusted_p_value_bh"] = np.nan
    mask = out["p_value"].notna()
    if mask.any():
        p_values = out.loc[mask, "p_value"].astype(float).tolist()
        out.loc[mask, "adjusted_p_value_holm"] = holm_correction(p_values)
        out.loc[mask, "adjusted_p_value_bh"] = benjamini_hochberg(p_values)

    out["significant_holm_0_05"] = out["adjusted_p_value_holm"].lt(0.05)
    out["practical_direction"] = np.select(
        [
            out["metric_name"].eq("false_alarm_rate") & out["mean_delta"].lt(0),
            out["metric_name"].eq("brier_score") & out["mean_delta"].lt(0),
            ~out["metric_name"].isin(["false_alarm_rate", "brier_score"])
            & out["mean_delta"].gt(0),
        ],
        ["improved", "improved", "improved"],
        default="not_improved",
    )
    out["interpretation"] = np.where(
        out["significant_holm_0_05"] & out["practical_direction"].eq("improved"),
        "통계적으로 유의하고 실질 개선 방향",
        np.where(
            out["practical_direction"].eq("improved"),
            "개선 방향이나 보정 후 유의성은 약함",
            "개선 근거 부족 또는 악화",
        ),
    )
    return out


def generate_statistical_tests(
    report_dir: Path = REPORT_DIR,
    n_bootstrap: int = 100,
    random_state: int = 42,
    top_n: int = 3,
    max_bootstrap_rows: int = 50_000,
) -> pd.DataFrame:
    metrics, oof, august = load_reports(report_dir)
    lb = leaderboard(metrics)
    references = select_reference_models(lb)
    candidates = select_candidates(lb, references, top_n=top_n)

    outputs = [
        paired_fold_tests(metrics, lb, references, candidates),
        oof_prediction_tests(
            oof,
            lb,
            references,
            candidates,
            n_bootstrap,
            random_state,
            max_bootstrap_rows,
        ),
        august_false_alarm_tests(august, lb, references, candidates),
    ]
    results = pd.concat([df for df in outputs if not df.empty], ignore_index=True)
    results = add_adjusted_p_values(results)
    path = report_dir / "statistical_tests.csv"
    results.to_csv(path, index=False)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--max-bootstrap-rows", type=int, default=50_000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = generate_statistical_tests(
        report_dir=Path(args.report_dir),
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
        top_n=args.top_n,
        max_bootstrap_rows=args.max_bootstrap_rows,
    )
    print(f"saved reports/statistical_tests.csv rows={len(result)}")
