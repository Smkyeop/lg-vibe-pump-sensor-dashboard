from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover - optional dependency
    LGBMClassifier = None

from .data import abnormal_event_summary, prepare_modeling_frame
from .features import FeatureConfig, SensorPreprocessor, build_features
from .metrics import (
    choose_threshold,
    classification_metrics,
    event_level_metrics,
    metric_rows,
)
from .splits import (
    august_false_alarm_split,
    event_aware_splits,
    stratified_oof_splits,
)


@dataclass(frozen=True)
class ExperimentSpec:
    preprocessing_variant: str
    outlier_variant: str
    feature_variant: str
    imbalance_variant: str
    model_name: str

    @property
    def experiment_id(self) -> str:
        payload = json.dumps(self.__dict__, sort_keys=True)
        suffix = hashlib.md5(payload.encode("utf-8")).hexdigest()[:8]
        return f"{self.model_name}_{suffix}"


REPORT_COLUMNS = [
    "experiment_id",
    "protocol",
    "fold",
    "event_id",
    "timestamp",
    "y_true",
    "y_proba",
    "threshold",
    "y_pred",
    "model_name",
    "preprocessing_variant",
    "outlier_variant",
    "feature_variant",
    "imbalance_variant",
    "split",
]


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def first_build_specs(config: dict[str, Any]) -> list[ExperimentSpec]:
    scope = config["first_build_scope"]
    return [
        ExperimentSpec(
            preprocessing_variant=preprocessing,
            outlier_variant=outlier,
            feature_variant=feature,
            imbalance_variant=imbalance,
            model_name=model,
        )
        for preprocessing, outlier, feature, imbalance, model in product(
            scope["preprocessing_variants"],
            scope["outlier_variants"],
            scope["feature_variants"],
            scope["imbalance_variants"],
            scope["models"],
        )
    ]


def performance_lane_specs(config: dict[str, Any]) -> list[ExperimentSpec]:
    """Focused next lane: lag/rolling features with LightGBM and weighting."""
    base = config["first_build_scope"]
    lane = base["next_performance_lane"]
    return [
        ExperimentSpec(
            preprocessing_variant=preprocessing,
            outlier_variant=outlier,
            feature_variant=feature,
            imbalance_variant=imbalance,
            model_name=model,
        )
        for preprocessing, outlier, feature, imbalance, model in product(
            base["preprocessing_variants"],
            base["outlier_variants"],
            lane["feature_variants"],
            lane["imbalance_variants"],
            lane["models"],
        )
        if imbalance != "imbalance_threshold"
    ]


def columns_for_variant(
    feature_cols: list[str],
    config: dict[str, Any],
    preprocessing_variant: str,
) -> list[str]:
    drop_columns = set(
        config["preprocessing_variants"][preprocessing_variant].get("drop_columns", [])
    )
    return [col for col in feature_cols if col not in drop_columns]


def class_weight_multiplier(y: pd.Series) -> np.ndarray:
    positives = y.eq(1).sum()
    negatives = y.eq(0).sum()
    if positives == 0:
        return np.ones(len(y), dtype=float)
    positive_weight = negatives / positives
    return np.where(y.to_numpy() == 1, positive_weight, 1.0)


def build_model(spec: ExperimentSpec, random_state: int) -> Any:
    weighted = spec.imbalance_variant == "imbalance_weighted"

    if spec.model_name == "dummy_classifier":
        return DummyClassifier(strategy="prior", random_state=random_state)
    if spec.model_name == "logistic_regression":
        return Pipeline(
            steps=[
                (
                    "preprocess",
                    SensorPreprocessor(
                        strategy=spec.preprocessing_variant,
                        outlier_strategy=spec.outlier_variant,
                    ),
                ),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced" if weighted else None,
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if spec.model_name == "random_forest":
        return Pipeline(
            steps=[
                (
                    "preprocess",
                    SensorPreprocessor(
                        strategy=spec.preprocessing_variant,
                        outlier_strategy=spec.outlier_variant,
                    ),
                ),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=12,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample" if weighted else None,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if spec.model_name == "hist_gradient_boosting":
        return Pipeline(
            steps=[
                (
                    "preprocess",
                    SensorPreprocessor(
                        strategy=spec.preprocessing_variant,
                        outlier_strategy=spec.outlier_variant,
                    ),
                ),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_iter=300,
                        max_leaf_nodes=31,
                        l2_regularization=0.1,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if spec.model_name == "lightgbm":
        if LGBMClassifier is None:
            raise ImportError("lightgbm is not installed")
        return Pipeline(
            steps=[
                (
                    "preprocess",
                    SensorPreprocessor(
                        strategy=spec.preprocessing_variant,
                        outlier_strategy=spec.outlier_variant,
                    ),
                ),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=600,
                        learning_rate=0.05,
                        num_leaves=31,
                        min_child_samples=50,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=1.0,
                        class_weight="balanced" if weighted else None,
                        random_state=random_state,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported model: {spec.model_name}")


def fit_model(model: Any, X: pd.DataFrame, y: pd.Series, spec: ExperimentSpec) -> Any:
    if spec.model_name == "hist_gradient_boosting" and spec.imbalance_variant == "imbalance_weighted":
        weights = class_weight_multiplier(y)
        model.fit(X, y, model__sample_weight=weights)
    else:
        model.fit(X, y)
    return model


def predict_positive_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:
        only_class = int(model.classes_[0]) if hasattr(model, "classes_") else 0
        return np.ones(len(X)) if only_class == 1 else np.zeros(len(X))
    return proba[:, list(model.classes_).index(1)]


def split_collections(df: pd.DataFrame, random_state: int) -> dict[str, list[dict[str, Any]]]:
    return {
        "stratified_oof": stratified_oof_splits(df, random_state=random_state),
        "event_aware": event_aware_splits(df),
    }


def prediction_frame(
    df: pd.DataFrame,
    idx: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    spec: ExperimentSpec,
    protocol: str,
    fold: int,
    event_id: int | None,
    split: str,
) -> pd.DataFrame:
    y_true = df.loc[idx, "target"].to_numpy()
    out = pd.DataFrame(
        {
            "experiment_id": spec.experiment_id,
            "protocol": protocol,
            "fold": fold,
            "event_id": df.loc[idx, "event_id"].to_numpy(),
            "timestamp": df.loc[idx, "timestamp"].to_numpy(),
            "y_true": y_true,
            "y_proba": y_proba,
            "threshold": threshold,
            "y_pred": (y_proba >= threshold).astype(int),
            "model_name": spec.model_name,
            "preprocessing_variant": spec.preprocessing_variant,
            "outlier_variant": spec.outlier_variant,
            "feature_variant": spec.feature_variant,
            "imbalance_variant": spec.imbalance_variant,
            "split": split,
        }
    )
    if event_id is not None:
        out["validation_event_id"] = event_id
    return out


def run_spec(
    df: pd.DataFrame,
    X_all: pd.DataFrame,
    spec: ExperimentSpec,
    random_state: int,
    model_dir: Path,
) -> tuple[list[pd.DataFrame], list[dict[str, object]], list[pd.DataFrame]]:
    predictions: list[pd.DataFrame] = []
    metric_records: list[dict[str, object]] = []
    event_records: list[pd.DataFrame] = []

    for protocol, splits in split_collections(df, random_state).items():
        protocol_predictions = []
        for split in splits:
            train_idx = split["train_idx"]
            val_idx = split["val_idx"]
            model = build_model(spec, random_state)
            fit_model(model, X_all.loc[train_idx], df.loc[train_idx, "target"], spec)

            y_true = df.loc[val_idx, "target"].to_numpy()
            y_proba = predict_positive_proba(model, X_all.loc[val_idx])
            threshold = choose_threshold(y_true, y_proba)
            pred_df = prediction_frame(
                df=df,
                idx=val_idx,
                y_proba=y_proba,
                threshold=threshold,
                spec=spec,
                protocol=protocol,
                fold=int(split["fold"]),
                event_id=split["event_id"],
                split="oof",
            )
            predictions.append(pred_df)
            protocol_predictions.append(pred_df)

            meta = {
                "experiment_id": spec.experiment_id,
                "protocol": protocol,
                "fold": int(split["fold"]),
                "event_id": split["event_id"],
                "model_name": spec.model_name,
                "preprocessing_variant": spec.preprocessing_variant,
                "outlier_variant": spec.outlier_variant,
                "feature_variant": spec.feature_variant,
                "imbalance_variant": spec.imbalance_variant,
            }
            metric_records.extend(
                metric_rows(classification_metrics(y_true, y_proba, threshold), meta)
            )

        if protocol_predictions:
            protocol_oof = pd.concat(protocol_predictions, ignore_index=True)
            threshold = choose_threshold(
                protocol_oof["y_true"].to_numpy(),
                protocol_oof["y_proba"].to_numpy(),
            )
            events = event_level_metrics(protocol_oof, threshold)
            if not events.empty:
                events.insert(0, "experiment_id", spec.experiment_id)
                events.insert(1, "protocol", protocol)
                event_records.append(events)

    august = august_false_alarm_split(df)
    model = build_model(spec, random_state)
    fit_model(model, X_all.loc[august["train_idx"]], df.loc[august["train_idx"], "target"], spec)
    y_proba = predict_positive_proba(model, X_all.loc[august["val_idx"]])
    threshold = 0.5
    august_df = prediction_frame(
        df=df,
        idx=august["val_idx"],
        y_proba=y_proba,
        threshold=threshold,
        spec=spec,
        protocol="august_false_alarm_test",
        fold=0,
        event_id=None,
        split="august_false_alarm_test",
    )
    predictions.append(august_df)
    metric_records.extend(
        metric_rows(
            classification_metrics(
                august_df["y_true"].to_numpy(),
                august_df["y_proba"].to_numpy(),
                threshold,
            ),
            {
                "experiment_id": spec.experiment_id,
                "protocol": "august_false_alarm_test",
                "fold": 0,
                "event_id": None,
                "model_name": spec.model_name,
                "preprocessing_variant": spec.preprocessing_variant,
                "outlier_variant": spec.outlier_variant,
                "feature_variant": spec.feature_variant,
                "imbalance_variant": spec.imbalance_variant,
            },
        )
    )
    joblib.dump(model, model_dir / f"{spec.experiment_id}.joblib")

    return predictions, metric_records, event_records


def run_experiments(
    config_path: str | Path = "experiments/experiment_config.yaml",
    max_experiments: int | None = None,
    scope: str = "first_build",
    append: bool = True,
) -> None:
    config = load_config(config_path)
    random_state = int(config["project"].get("random_seed", 42))
    df = prepare_modeling_frame(config["project"]["data_path"])

    report_dir = Path("reports")
    model_dir = Path("models")
    report_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)

    event_summary = abnormal_event_summary(df)
    event_summary.to_csv(report_dir / "event_summary.csv", index=False)

    all_predictions: list[pd.DataFrame] = []
    all_metric_records: list[dict[str, object]] = []
    all_event_records: list[pd.DataFrame] = []

    if scope == "performance_lane":
        specs = performance_lane_specs(config)
    else:
        specs = first_build_specs(config)
    if max_experiments is not None:
        specs = specs[:max_experiments]

    for i, spec in enumerate(specs, start=1):
        print(f"[{i}/{len(specs)}] {spec.experiment_id}")
        feature_df, feature_cols = build_features(df, FeatureConfig(variant=spec.feature_variant))
        selected_cols = columns_for_variant(feature_cols, config, spec.preprocessing_variant)
        X_all = feature_df[selected_cols]
        predictions, metrics, events = run_spec(
            df=df,
            X_all=X_all,
            spec=spec,
            random_state=random_state,
            model_dir=model_dir,
        )
        all_predictions.extend(predictions)
        all_metric_records.extend(metrics)
        all_event_records.extend(events)

    predictions_df = pd.concat(all_predictions, ignore_index=True)
    for col in REPORT_COLUMNS:
        if col not in predictions_df.columns:
            predictions_df[col] = pd.NA
    oof_df = predictions_df[predictions_df["split"].eq("oof")].copy()
    august_df = predictions_df[
        predictions_df["split"].eq("august_false_alarm_test")
    ].copy()
    metrics_df = pd.DataFrame(all_metric_records)
    event_df = (
        pd.concat(all_event_records, ignore_index=True)
        if all_event_records
        else pd.DataFrame()
    )

    if append:
        existing_oof = report_dir / "oof_predictions.parquet"
        if existing_oof.exists():
            oof_df = pd.concat([pd.read_parquet(existing_oof), oof_df], ignore_index=True)
            oof_df = oof_df.drop_duplicates(
                ["experiment_id", "protocol", "fold", "timestamp"], keep="last"
            )

        existing_august = report_dir / "august_false_alarm_predictions.parquet"
        if existing_august.exists():
            august_df = pd.concat(
                [pd.read_parquet(existing_august), august_df],
                ignore_index=True,
            )
            august_df = august_df.drop_duplicates(
                ["experiment_id", "protocol", "fold", "timestamp"], keep="last"
            )

        existing_metrics = report_dir / "experiment_results.csv"
        if existing_metrics.exists():
            metrics_df = pd.concat(
                [pd.read_csv(existing_metrics), metrics_df],
                ignore_index=True,
            )
            metrics_df = metrics_df.drop_duplicates(
                [
                    "experiment_id",
                    "protocol",
                    "fold",
                    "event_id",
                    "metric_name",
                ],
                keep="last",
            )

        existing_events = report_dir / "event_level_results.csv"
        if existing_events.exists() and not event_df.empty:
            event_df = pd.concat(
                [pd.read_csv(existing_events), event_df],
                ignore_index=True,
            )
            event_df = event_df.drop_duplicates(
                ["experiment_id", "protocol", "event_id"],
                keep="last",
            )

    oof_df.to_parquet(report_dir / "oof_predictions.parquet", index=False)
    august_df.to_parquet(
        report_dir / "august_false_alarm_predictions.parquet",
        index=False,
    )

    metrics_df.to_csv(
        report_dir / "experiment_results.csv",
        index=False,
    )

    if not event_df.empty:
        event_df.to_csv(report_dir / "event_level_results.csv", index=False)
    else:
        pd.DataFrame().to_csv(report_dir / "event_level_results.csv", index=False)

    pd.DataFrame(
        columns=[
            "baseline_experiment_id",
            "candidate_experiment_id",
            "protocol",
            "metric_name",
            "test",
            "p_value",
            "adjusted_p_value",
            "effect_size",
        ]
    ).to_csv(report_dir / "statistical_tests.csv", index=False)

    print(f"saved predictions: {report_dir / 'oof_predictions.parquet'}")
    print(f"saved august predictions: {report_dir / 'august_false_alarm_predictions.parquet'}")
    print(f"saved metrics: {report_dir / 'experiment_results.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiments/experiment_config.yaml",
        help="Path to experiment YAML config.",
    )
    parser.add_argument(
        "--max-experiments",
        type=int,
        default=None,
        help="Optional cap for smoke tests.",
    )
    parser.add_argument(
        "--scope",
        choices=["first_build", "performance_lane"],
        default="first_build",
        help="Experiment scope to run.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite report files instead of appending/upserting by experiment id.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiments(args.config, args.max_experiments, args.scope, append=not args.overwrite)
