from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .data import get_sensor_columns


@dataclass(frozen=True)
class FeatureConfig:
    variant: str = "feature_raw"
    lag_minutes: tuple[int, ...] = (1, 5, 10)
    rolling_windows_minutes: tuple[int, ...] = (5, 30, 60)


def build_features(
    df: pd.DataFrame,
    config: FeatureConfig = FeatureConfig(),
) -> tuple[pd.DataFrame, list[str]]:
    """Build feature matrix while keeping timestamp and target columns outside X."""
    out = df.copy()
    sensor_cols = get_sensor_columns(out)
    feature_cols = list(sensor_cols)

    if config.variant in {"feature_lag", "feature_lag_rolling", "feature_rolling_basic"}:
        if config.variant in {"feature_lag", "feature_lag_rolling"}:
            for lag in config.lag_minutes:
                lagged = out[sensor_cols].shift(lag).add_suffix(f"_lag_{lag}")
                out = pd.concat([out, lagged], axis=1)
                feature_cols.extend(lagged.columns.tolist())

        if config.variant in {"feature_rolling_basic", "feature_lag_rolling"}:
            for window in config.rolling_windows_minutes:
                rolling = out[sensor_cols].rolling(window=window, min_periods=1)
                mean_df = rolling.mean().add_suffix(f"_roll_mean_{window}")
                std_df = rolling.std().fillna(0).add_suffix(f"_roll_std_{window}")
                out = pd.concat([out, mean_df, std_df], axis=1)
                feature_cols.extend(mean_df.columns.tolist())
                feature_cols.extend(std_df.columns.tolist())

    return out, feature_cols


class SensorPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-safe preprocessing for sensor feature matrices."""

    def __init__(
        self,
        strategy: str = "missing_median",
        outlier_strategy: str = "outlier_none",
    ) -> None:
        self.strategy = strategy
        self.outlier_strategy = outlier_strategy

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "SensorPreprocessor":
        X_df = self._to_frame(X)
        self.columns_ = X_df.columns.tolist()
        self.medians_ = X_df.median(numeric_only=True).fillna(0)
        self.lower_bounds_ = pd.Series(index=self.columns_, dtype=float)
        self.upper_bounds_ = pd.Series(index=self.columns_, dtype=float)

        if self.outlier_strategy == "outlier_p01_p99":
            self.lower_bounds_ = X_df.quantile(0.01)
            self.upper_bounds_ = X_df.quantile(0.99)
        elif self.outlier_strategy == "outlier_iqr":
            q1 = X_df.quantile(0.25)
            q3 = X_df.quantile(0.75)
            iqr = q3 - q1
            self.lower_bounds_ = q1 - 3.0 * iqr
            self.upper_bounds_ = q3 + 3.0 * iqr

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_df = self._to_frame(X).copy()
        X_df = X_df.reindex(columns=self.columns_)

        if self.strategy == "missing_ffill_median":
            X_df = X_df.ffill()

        X_df = X_df.fillna(self.medians_)

        if self.outlier_strategy in {"outlier_p01_p99", "outlier_iqr"}:
            X_df = X_df.clip(self.lower_bounds_, self.upper_bounds_, axis=1)

        return X_df.to_numpy(dtype=float)

    @staticmethod
    def _to_frame(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X)
