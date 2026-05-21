from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "pump-sensor-data" / "sensor.csv"
REPORT_DIR = BASE_DIR / "reports"


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["target"] = df["machine_status"].isin(["RECOVERING", "BROKEN"]).astype(int)
    sensor_cols = [col for col in df.columns if col.startswith("sensor_")]

    rows = []
    for col in sensor_cols:
        normal = df.loc[df["target"].eq(0), col].dropna()
        abnormal = df.loc[df["target"].eq(1), col].dropna()
        if normal.empty or abnormal.empty:
            continue
        pooled_iqr = df[col].quantile(0.75) - df[col].quantile(0.25)
        rows.append(
            {
                "feature": col,
                "normal_median": normal.median(),
                "abnormal_median": abnormal.median(),
                "normal_p25": normal.quantile(0.25),
                "normal_p75": normal.quantile(0.75),
                "abnormal_p25": abnormal.quantile(0.25),
                "abnormal_p75": abnormal.quantile(0.75),
                "standardized_median_diff": (
                    (abnormal.median() - normal.median()) / pooled_iqr
                    if pooled_iqr
                    else 0.0
                ),
                "missing_rate": df[col].isna().mean(),
            }
        )

    feature_summary = pd.DataFrame(rows)
    feature_summary["importance_proxy"] = feature_summary[
        "standardized_median_diff"
    ].abs()
    feature_summary = feature_summary.sort_values(
        "importance_proxy",
        ascending=False,
    )
    feature_summary.to_csv(REPORT_DIR / "feature_univariate_analysis.csv", index=False)

    top_features = feature_summary.head(8)["feature"].tolist()
    oof_path = REPORT_DIR / "oof_predictions.parquet"
    august_path = REPORT_DIR / "august_false_alarm_predictions.parquet"
    if august_path.exists():
        august = pd.read_parquet(august_path)
        (
            august.groupby("experiment_id", as_index=False)
            .agg(
                y_pred=("y_pred", "mean"),
                n_rows=("y_pred", "size"),
                max_score=("y_proba", "max"),
                mean_score=("y_proba", "mean"),
            )
            .rename(columns={"y_pred": "false_alarm_rate"})
            .to_csv(REPORT_DIR / "august_false_alarm_summary.csv", index=False)
        )

    if not oof_path.exists() or not top_features:
        return

    oof = pd.read_parquet(oof_path)
    oof["timestamp"] = pd.to_datetime(oof["timestamp"])
    oof["is_error"] = oof["y_true"].ne(oof["y_pred"])
    oof["margin"] = (oof["y_proba"] - oof["threshold"]).abs()

    dashboard_parts = []
    for _, group in oof.groupby(["experiment_id", "protocol"], dropna=False):
        errors = group[group["is_error"]]
        errors = errors.sample(min(1_000, len(errors)), random_state=42)
        near = group.sort_values("margin").head(600)
        far = group.sort_values("margin", ascending=False).head(600)
        correct_sample = group[~group["is_error"]].sample(
            min(400, max(0, (~group["is_error"]).sum())),
            random_state=42,
        )
        dashboard_parts.extend([errors, near, far, correct_sample])

    if dashboard_parts:
        oof_dashboard = (
            pd.concat(dashboard_parts, ignore_index=True)
            .drop_duplicates(["experiment_id", "protocol", "timestamp"])
            .sort_values(["experiment_id", "protocol", "timestamp"])
        )
        oof_dashboard.to_parquet(
            REPORT_DIR / "oof_predictions_dashboard.parquet",
            index=False,
        )

    best_experiment = (
        oof.groupby("experiment_id")["y_proba"]
        .mean()
        .sort_values(ascending=False)
        .index[0]
    )
    pred = oof[oof["experiment_id"].eq(best_experiment)].copy()
    pred["is_error"] = pred["y_true"].ne(pred["y_pred"])
    errors = pred[pred["is_error"]].copy()
    if errors.empty:
        return

    errors["margin"] = (errors["y_proba"] - errors["threshold"]).abs()
    selected_times = pd.concat(
        [
            errors.sort_values("margin").head(10),
            errors.sort_values("margin", ascending=False).head(10),
        ]
    )["timestamp"].drop_duplicates()

    windows = []
    for timestamp in selected_times:
        start = timestamp - pd.Timedelta(minutes=180)
        end = timestamp + pd.Timedelta(minutes=180)
        window = df[df["timestamp"].between(start, end)][
            ["timestamp", "machine_status", "target", *top_features]
        ].copy()
        window["selected_error_timestamp"] = timestamp
        windows.append(window)

    if windows:
        pd.concat(windows, ignore_index=True).to_parquet(
            REPORT_DIR / "error_sensor_windows.parquet",
            index=False,
        )


if __name__ == "__main__":
    main()
