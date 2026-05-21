from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "pump-sensor-data" / "sensor.csv"
REPORT_DIR = BASE_DIR / "reports"
MODEL_DIR = BASE_DIR / "models"


st.set_page_config(
    page_title="Pump Sensor Model Dashboard",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def read_parquet_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_sensor_sample(max_rows: int = 220_320) -> pd.DataFrame:
    if not DATA_PATH.exists():
        return pd.DataFrame()
    usecols = ["timestamp", "machine_status"] + [f"sensor_{i:02d}" for i in range(52)]
    df = pd.read_csv(DATA_PATH, usecols=lambda col: col in usecols)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["target"] = df["machine_status"].isin(["RECOVERING", "BROKEN"]).astype(int)
    if len(df) > max_rows:
        return df.sample(max_rows, random_state=42).sort_values("timestamp")
    return df.sort_values("timestamp")


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict[str, pd.DataFrame]:
    august_summary = read_csv_if_exists(REPORT_DIR / "august_false_alarm_summary.csv")
    if not august_summary.empty and "false_alarm_rate" in august_summary:
        august_summary = august_summary.rename(columns={"false_alarm_rate": "y_pred"})
    return {
        "metrics": read_csv_if_exists(REPORT_DIR / "experiment_results.csv"),
        "stat_tests": read_csv_if_exists(REPORT_DIR / "statistical_tests.csv"),
        "events": read_csv_if_exists(REPORT_DIR / "event_level_results.csv"),
        "event_summary": read_csv_if_exists(REPORT_DIR / "event_summary.csv"),
        "oof": read_parquet_if_exists(
            REPORT_DIR / "oof_predictions_dashboard.parquet"
        ),
        "august": august_summary
        if not august_summary.empty
        else read_parquet_if_exists(REPORT_DIR / "august_false_alarm_predictions.parquet"),
        "feature_univariate": read_csv_if_exists(
            REPORT_DIR / "feature_univariate_analysis.csv"
        ),
        "error_windows": read_parquet_if_exists(
            REPORT_DIR / "error_sensor_windows.parquet"
        ),
    }


def metric_leaderboard(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()

    id_cols = [
        "experiment_id",
        "protocol",
        "model_name",
        "preprocessing_variant",
        "outlier_variant",
        "feature_variant",
        "imbalance_variant",
    ]
    table = (
        metrics.pivot_table(
            index=id_cols,
            columns="metric_name",
            values="metric_value",
            aggfunc="mean",
        )
        .reset_index()
        .sort_values(
            by=[col for col in ["pr_auc", "f1_abnormal", "recall"] if col in metrics["metric_name"].unique()],
            ascending=False,
            na_position="last",
        )
    )
    return table


def select_best_experiment(leaderboard: pd.DataFrame) -> str | None:
    if leaderboard.empty:
        return None
    preferred = leaderboard[leaderboard["protocol"].eq("event_aware")]
    if preferred.empty:
        preferred = leaderboard[leaderboard["protocol"].eq("stratified_oof")]
    if preferred.empty:
        preferred = leaderboard
    sort_cols = [col for col in ["pr_auc", "f1_abnormal", "recall"] if col in preferred]
    if sort_cols:
        preferred = preferred.sort_values(sort_cols, ascending=False, na_position="last")
    return str(preferred.iloc[0]["experiment_id"])


def summarize_method_effects(leaderboard: pd.DataFrame) -> pd.DataFrame:
    if leaderboard.empty or "pr_auc" not in leaderboard:
        return pd.DataFrame()

    rows = []
    for col, label in [
        ("model_name", "모델"),
        ("preprocessing_variant", "전처리"),
        ("feature_variant", "Feature"),
        ("imbalance_variant", "불균형 처리"),
    ]:
        if col not in leaderboard:
            continue
        grouped = (
            leaderboard.groupby(col, dropna=False)
            .agg(
                n_experiments=("experiment_id", "nunique"),
                mean_pr_auc=("pr_auc", "mean"),
                mean_f1=("f1_abnormal", "mean"),
                mean_recall=("recall", "mean"),
            )
            .reset_index()
            .rename(columns={col: "method"})
        )
        grouped.insert(0, "axis", label)
        rows.append(grouped)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def find_model_file(experiment_id: str | None) -> Path | None:
    if not experiment_id:
        return None
    path = MODEL_DIR / f"{experiment_id}.joblib"
    return path if path.exists() else None


def unwrap_model(model: Any) -> Any:
    if hasattr(model, "named_steps") and "model" in model.named_steps:
        return model.named_steps["model"]
    return model


def model_importance(model_path: Path | None, feature_names: list[str]) -> pd.DataFrame:
    if model_path is None:
        return pd.DataFrame()
    try:
        model = unwrap_model(joblib.load(model_path))
    except Exception:
        return pd.DataFrame()

    values = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_).ravel())

    if values is None or len(values) != len(feature_names):
        return pd.DataFrame()

    out = pd.DataFrame({"feature": feature_names, "importance": values})
    total = out["importance"].sum()
    out["importance_norm"] = out["importance"] / total if total else 0.0
    return out.sort_values("importance", ascending=False)


@st.cache_data(show_spinner=False)
def univariate_feature_analysis() -> pd.DataFrame:
    precomputed = read_csv_if_exists(REPORT_DIR / "feature_univariate_analysis.csv")
    if not precomputed.empty:
        return precomputed

    df = load_sensor_sample()
    if df.empty:
        return pd.DataFrame()
    sensor_cols = [col for col in df.columns if col.startswith("sensor_")]
    rows: list[dict[str, float | str]] = []
    y = df["target"].to_numpy()

    for col in sensor_cols:
        series = df[col]
        normal = series[df["target"].eq(0)].dropna()
        abnormal = series[df["target"].eq(1)].dropna()
        if len(normal) < 10 or len(abnormal) < 10:
            continue

        normal_median = normal.median()
        abnormal_median = abnormal.median()
        pooled_iqr = series.quantile(0.75) - series.quantile(0.25)
        effect = (abnormal_median - normal_median) / pooled_iqr if pooled_iqr else 0.0

        try:
            p_value = mannwhitneyu(normal, abnormal, alternative="two-sided").pvalue
        except ValueError:
            p_value = np.nan

        valid = series.notna()
        try:
            roc_auc = roc_auc_score(y[valid], series[valid])
            roc_auc = max(roc_auc, 1 - roc_auc)
        except ValueError:
            roc_auc = np.nan
        try:
            pr_auc = average_precision_score(y[valid], series[valid])
        except ValueError:
            pr_auc = np.nan

        rows.append(
            {
                "feature": col,
                "normal_median": normal_median,
                "abnormal_median": abnormal_median,
                "standardized_median_diff": effect,
                "missing_rate": series.isna().mean(),
                "mannwhitney_p_value": p_value,
                "univariate_roc_auc_abs": roc_auc,
                "univariate_pr_auc": pr_auc,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["importance_proxy"] = (
        out["standardized_median_diff"].abs().fillna(0)
        + out["univariate_roc_auc_abs"].sub(0.5).abs().fillna(0)
    )
    return out.sort_values("importance_proxy", ascending=False)


def format_metric_table(df: pd.DataFrame) -> pd.DataFrame:
    display = df.copy()
    numeric_cols = display.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        display[col] = display[col].round(4)
    return display


def insight_box(title: str, lines: list[str]) -> None:
    st.markdown(f"#### {title}")
    for line in lines:
        st.markdown(f"- {line}")


def best_rows_by_protocol(leaderboard: pd.DataFrame) -> pd.DataFrame:
    if leaderboard.empty:
        return pd.DataFrame()
    sort_cols = [col for col in ["pr_auc", "f1_abnormal", "recall"] if col in leaderboard]
    rows = []
    for protocol, group in leaderboard.groupby("protocol"):
        if sort_cols:
            group = group.sort_values(sort_cols, ascending=False, na_position="last")
        rows.append(group.iloc[0])
    return pd.DataFrame(rows)


def experiment_trends(leaderboard: pd.DataFrame, august: pd.DataFrame) -> list[str]:
    if leaderboard.empty:
        return ["아직 실험 결과가 없어 성능 트렌드를 판단할 수 없습니다."]

    lines = []
    by_protocol = best_rows_by_protocol(leaderboard)
    if not by_protocol.empty and "pr_auc" in by_protocol:
        protocol_text = ", ".join(
            f"{row.protocol}: PR-AUC {row.pr_auc:.3f}"
            for row in by_protocol.itertuples()
            if pd.notna(row.pr_auc)
        )
        if protocol_text:
            lines.append(f"프로토콜별 최고 성능은 {protocol_text}입니다.")

    if {"feature_variant", "pr_auc"}.issubset(leaderboard.columns):
        feature_rank = (
            leaderboard.groupby("feature_variant")["pr_auc"]
            .mean()
            .sort_values(ascending=False)
            .dropna()
        )
        if len(feature_rank) >= 2:
            lines.append(
                f"Feature 평균 성능은 `{feature_rank.index[0]}`가 가장 높고 "
                f"`{feature_rank.index[-1]}`가 가장 낮습니다."
            )

    if {"model_name", "pr_auc"}.issubset(leaderboard.columns):
        model_rank = (
            leaderboard.groupby("model_name")["pr_auc"]
            .mean()
            .sort_values(ascending=False)
            .dropna()
        )
        if len(model_rank) >= 2:
            lines.append(
                f"모델 계열 평균 PR-AUC는 `{model_rank.index[0]}`가 현재 가장 우세합니다."
            )

    if not august.empty:
        false_alarm = (
            august.groupby("experiment_id")["y_pred"]
            .mean()
            .sort_values()
        )
        if not false_alarm.empty:
            lines.append(
                f"August 정상 기간 false alarm rate는 "
                f"{false_alarm.min():.2%}~{false_alarm.max():.2%} 범위입니다."
            )

    return lines or ["현재 실험 수가 적어 뚜렷한 trend는 아직 확인되지 않았습니다."]


def dynamic_stat_tests(metrics: pd.DataFrame, leaderboard: pd.DataFrame) -> pd.DataFrame:
    """Compute lightweight paired Wilcoxon tests for top candidates vs baseline."""
    if metrics.empty or leaderboard.empty:
        return pd.DataFrame()

    baseline_candidates = leaderboard[
        leaderboard["model_name"].isin(["dummy_classifier", "logistic_regression"])
    ]
    if baseline_candidates.empty:
        baseline_candidates = leaderboard

    baseline_id = str(
        baseline_candidates.sort_values(
            [col for col in ["pr_auc", "f1_abnormal"] if col in baseline_candidates],
            ascending=False,
            na_position="last",
        ).iloc[0]["experiment_id"]
    )

    top_ids = (
        leaderboard[leaderboard["experiment_id"].ne(baseline_id)]
        .sort_values(
            [col for col in ["pr_auc", "f1_abnormal", "recall"] if col in leaderboard],
            ascending=False,
            na_position="last",
        )["experiment_id"]
        .drop_duplicates()
        .head(3)
        .tolist()
    )

    rows = []
    for candidate_id in top_ids:
        for metric_name in ["pr_auc", "f1_abnormal", "recall", "precision"]:
            base = metrics[
                (metrics["experiment_id"].eq(baseline_id))
                & (metrics["metric_name"].eq(metric_name))
            ][["protocol", "fold", "metric_value"]].rename(
                columns={"metric_value": "baseline"}
            )
            cand = metrics[
                (metrics["experiment_id"].eq(candidate_id))
                & (metrics["metric_name"].eq(metric_name))
            ][["protocol", "fold", "metric_value"]].rename(
                columns={"metric_value": "candidate"}
            )
            paired = base.merge(cand, on=["protocol", "fold"]).dropna()
            if len(paired) < 2:
                continue
            diff = paired["candidate"] - paired["baseline"]
            p_value = 1.0 if np.allclose(diff, 0) else wilcoxon(diff).pvalue
            rows.append(
                {
                    "baseline_experiment_id": baseline_id,
                    "candidate_experiment_id": candidate_id,
                    "metric_name": metric_name,
                    "n_pairs": len(paired),
                    "mean_delta": diff.mean(),
                    "p_value": p_value,
                    "interpretation": "개선 가능성 있음"
                    if diff.mean() > 0
                    else "baseline 대비 개선 근거 약함",
                }
            )
    return pd.DataFrame(rows)


def statistical_test_summary(stat_tests: pd.DataFrame) -> list[str]:
    if stat_tests.empty:
        return ["통계검증 결과가 아직 생성되지 않았습니다."]

    lines = []
    significant = stat_tests[
        stat_tests.get("significant_holm_0_05", pd.Series(False, index=stat_tests.index)).eq(True)
    ]
    improved = significant[
        significant.get("practical_direction", pd.Series("", index=significant.index)).eq("improved")
    ]
    if not improved.empty:
        top = improved.sort_values(
            ["test_family", "candidate_experiment_id", "metric_name"]
        ).iloc[0]
        lines.append(
            f"Holm 보정 후 유의한 개선 결과가 {len(improved):,}건 확인됐습니다. "
            f"대표적으로 `{top['candidate_experiment_id']}`가 "
            f"`{top['metric_name']}` 기준 개선 방향입니다."
        )
    else:
        lines.append("Holm 보정 후 0.05 기준으로 유의한 개선 결과는 제한적입니다.")

    fold_tests = stat_tests[stat_tests["test_family"].eq("paired_fold_metric")]
    if not fold_tests.empty:
        best_delta = fold_tests.sort_values("mean_delta", ascending=False).iloc[0]
        lines.append(
            f"Fold 단위 Wilcoxon에서는 `{best_delta['metric_name']}`의 최대 평균 개선폭이 "
            f"{best_delta['mean_delta']:.3f}입니다. 다만 fold 수가 작아 p-value는 보수적으로 해석해야 합니다."
        )

    mcnemar = stat_tests[stat_tests["test_family"].eq("paired_prediction_error")]
    if not mcnemar.empty:
        best_error = mcnemar.sort_values("mean_delta", ascending=False).iloc[0]
        lines.append(
            f"McNemar 검정에서는 `{best_error['candidate_experiment_id']}`가 "
            f"`{best_error['protocol']}`에서 paired error pattern을 가장 크게 개선했습니다."
        )

    bootstrap = stat_tests[stat_tests["test_family"].eq("oof_bootstrap_delta")]
    if not bootstrap.empty and {"ci_low", "ci_high"}.issubset(bootstrap.columns):
        positive_ci = bootstrap[bootstrap["ci_low"].fillna(-np.inf).gt(0)]
        lines.append(
            f"Bootstrap CI 기준 0을 넘는 개선 구간은 {len(positive_ci):,}건입니다. "
            "이는 OOF 예측 분포에서도 개선이 반복되는지 보는 보조 근거입니다."
        )

    return lines


def feature_names_for_variant(
    sensor_cols: list[str],
    feature_variant: str,
    preprocessing_variant: str,
) -> list[str]:
    names = list(sensor_cols)
    if feature_variant in {"feature_lag", "feature_lag_rolling"}:
        for lag in (1, 5, 10):
            names.extend([f"{col}_lag_{lag}" for col in sensor_cols])
    if feature_variant in {"feature_rolling_basic", "feature_lag_rolling"}:
        for window in (5, 30, 60):
            names.extend([f"{col}_roll_mean_{window}" for col in sensor_cols])
            names.extend([f"{col}_roll_std_{window}" for col in sensor_cols])

    drop_cols = {"Unnamed: 0", "sensor_15"}
    if preprocessing_variant == "missing_drop_high":
        drop_cols.update({"sensor_50", "sensor_51"})
    return [name for name in names if name not in drop_cols]


def experiment_context(leaderboard: pd.DataFrame, experiment_id: str | None) -> pd.Series | None:
    if leaderboard.empty or experiment_id is None:
        return None
    rows = leaderboard[leaderboard["experiment_id"].eq(experiment_id)]
    if rows.empty:
        return None
    preferred = rows[rows["protocol"].eq("event_aware")]
    return (preferred if not preferred.empty else rows).iloc[0]


def error_trends(errors: pd.DataFrame, august: pd.DataFrame) -> list[str]:
    if errors.empty:
        return ["현재 threshold 기준 오분류가 없어 오류 trend를 판단할 수 없습니다."]

    near = errors.sort_values("margin").head(min(200, len(errors)))
    far = errors.sort_values("margin", ascending=False).head(min(200, len(errors)))
    fn_rate_near = near["error_type"].eq("false_negative").mean()
    fn_rate_far = far["error_type"].eq("false_negative").mean()
    fp_rate_far = far["error_type"].eq("false_positive").mean()

    lines = [
        f"임계치 근처 오류의 false negative 비율은 {fn_rate_near:.1%}, "
        f"큰 마진 오류의 false negative 비율은 {fn_rate_far:.1%}입니다."
    ]
    if fn_rate_far > fn_rate_near:
        lines.append(
            "큰 마진 false negative가 상대적으로 많아 현재 feature window가 실패 패턴을 충분히 포착하지 못했을 가능성이 있습니다."
        )
    if fp_rate_far > 0.5:
        lines.append(
            "큰 마진 오류가 false positive 중심이면 라벨보다 이른 조기 이상 신호이거나 정상 drift를 모델이 이상으로 오해했을 가능성이 큽니다."
        )
    if not august.empty:
        august_false_alarm = august["y_pred"].mean()
        lines.append(f"August 정상 기간 false alarm rate는 {august_false_alarm:.2%}입니다.")
    return lines


def tab_experiment_results(artifacts: dict[str, pd.DataFrame]) -> None:
    metrics = artifacts["metrics"]
    stat_tests = artifacts["stat_tests"]
    events = artifacts["events"]
    august = artifacts["august"]
    leaderboard = metric_leaderboard(metrics)

    st.subheader("실험 리더보드")
    if leaderboard.empty:
        st.warning("아직 실험 결과 파일이 없습니다. `python -m src.experiment`를 먼저 실행하세요.")
        return

    best_id = select_best_experiment(leaderboard)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("실험 수", f"{leaderboard['experiment_id'].nunique():,}")
    c2.metric("검증 프로토콜", f"{leaderboard['protocol'].nunique():,}")
    c3.metric("최고 후보", best_id or "-")
    if not august.empty:
        false_alarm_rate = august["y_pred"].mean()
        c4.metric("August false alarm rate", f"{false_alarm_rate:.2%}")
    else:
        c4.metric("August false alarm rate", "-")

    metric_cols = [
        "experiment_id",
        "protocol",
        "model_name",
        "preprocessing_variant",
        "feature_variant",
        "imbalance_variant",
        "pr_auc",
        "f1_abnormal",
        "recall",
        "precision",
        "balanced_accuracy",
        "brier_score",
    ]
    st.dataframe(
        format_metric_table(leaderboard[[col for col in metric_cols if col in leaderboard]]),
        width="stretch",
        hide_index=True,
    )

    st.subheader("방법론별 효과 요약")
    effect_table = summarize_method_effects(leaderboard)
    if effect_table.empty:
        st.info("PR-AUC가 계산된 실험이 부족해 방법론별 효과를 아직 비교하기 어렵습니다.")
    else:
        st.dataframe(format_metric_table(effect_table), width="stretch", hide_index=True)
        insight_box(
            "방법론 효과 해석",
            [
                "같은 protocol 안에서 비교해야 공정합니다. `stratified_oof`와 `event_aware`는 목적이 달라 절대값을 직접 비교하지 않습니다.",
                "rolling/lag feature가 raw feature보다 좋아지면 고장 직전 변화량이 예측에 중요하다는 뜻입니다.",
                "class weighting이 좋아지면 positive class 부족 문제가 모델 학습에 실제로 영향을 주고 있다는 신호입니다.",
            ],
        )

    st.subheader("통계검증")
    dynamic_tests = dynamic_stat_tests(metrics, leaderboard)
    if stat_tests.empty and dynamic_tests.empty:
        st.info(
            "통계검증 결과가 아직 없습니다. baseline 대비 후보 모델이 2개 이상 쌓이면 "
            "Wilcoxon, McNemar, bootstrap CI 결과를 이 영역에 표시합니다."
        )
    else:
        display_tests = stat_tests if not stat_tests.empty else dynamic_tests
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("검정 row 수", f"{len(display_tests):,}")
        if "significant_holm_0_05" in display_tests:
            c2.metric(
                "Holm 유의 개선",
                f"{display_tests['significant_holm_0_05'].fillna(False).sum():,}",
            )
        else:
            c2.metric("Holm 유의 개선", "-")
        c3.metric("검정 family", f"{display_tests['test_family'].nunique() if 'test_family' in display_tests else 1:,}")
        if "candidate_experiment_id" in display_tests:
            c4.metric("비교 후보", f"{display_tests['candidate_experiment_id'].nunique():,}")
        else:
            c4.metric("비교 후보", "-")

        insight_box("통계검증 핵심 해석", statistical_test_summary(display_tests))

        if "test_family" in display_tests:
            family = st.selectbox(
                "표시할 검정 종류",
                ["전체"] + sorted(display_tests["test_family"].dropna().unique().tolist()),
            )
            filtered_tests = (
                display_tests
                if family == "전체"
                else display_tests[display_tests["test_family"].eq(family)]
            )
        else:
            filtered_tests = display_tests

        important_cols = [
            "test_family",
            "test",
            "reference_name",
            "candidate_experiment_id",
            "protocol",
            "metric_name",
            "baseline_mean",
            "candidate_mean",
            "mean_delta",
            "ci_low",
            "ci_high",
            "p_value",
            "adjusted_p_value_holm",
            "significant_holm_0_05",
            "practical_direction",
            "interpretation",
        ]
        st.dataframe(
            format_metric_table(
                filtered_tests[[col for col in important_cols if col in filtered_tests]]
            ),
            width="stretch",
            hide_index=True,
        )
        insight_box(
            "통계검증 해석",
            [
                "`paired_fold_metric`은 fold별 metric 차이를 Wilcoxon으로 본 결과입니다.",
                "`paired_prediction_error`는 같은 timestamp에서 어느 모델이 더 맞췄는지 McNemar로 본 결과입니다.",
                "`oof_bootstrap_delta`는 OOF 예측을 재표본추출해 개선폭의 95% CI를 계산한 결과입니다.",
                "`normal_only_false_alarm`은 August 정상 기간에서 false alarm rate가 늘었는지 보는 운영 안정성 지표입니다.",
                "p-value는 우연 가능성의 단서이고, `mean_delta`와 CI는 실제 개선 폭입니다. 둘을 함께 봐야 합니다.",
            ],
        )

    st.subheader("Event-aware 검증")
    if not events.empty:
        detected_rate = events["detected"].mean()
        st.metric("Event recall", f"{detected_rate:.2%}")
        st.dataframe(format_metric_table(events), width="stretch", hide_index=True)
    else:
        st.info("event-level 결과가 아직 없습니다.")

    insight_box(
        "성능 Trend",
        experiment_trends(leaderboard, august),
    )
    insight_box(
        "구체화된 다음 실험",
        [
            "1차 고도화는 `python -m src.experiment --scope performance_lane`으로 rolling/lag feature + LightGBM을 실행합니다.",
            "상위 후보 3개가 쌓이면 baseline 대비 Wilcoxon 기반 paired metric 검증을 먼저 수행합니다.",
            "SMOTE는 class weighting, threshold tuning, calibration 이후에도 false negative가 남을 때 제한적으로 비교합니다.",
            "August false alarm이 높으면 모델을 더 복잡하게 만들기보다 threshold와 post-processing rule을 먼저 조정합니다.",
        ],
    )


def tab_feature_analysis(artifacts: dict[str, pd.DataFrame]) -> None:
    st.subheader("입력 변수 중요도와 통계적 차이")
    metrics = artifacts["metrics"]
    leaderboard = metric_leaderboard(metrics)
    best_id = select_best_experiment(leaderboard)

    raw_df = load_sensor_sample()
    uni = univariate_feature_analysis()
    sensor_cols = (
        [col for col in raw_df.columns if col.startswith("sensor_")]
        if not raw_df.empty
        else uni["feature"].tolist()
    )
    context = experiment_context(leaderboard, best_id)
    if context is not None:
        feature_names = feature_names_for_variant(
            sensor_cols,
            str(context["feature_variant"]),
            str(context["preprocessing_variant"]),
        )
    else:
        feature_names = sensor_cols
    importance = model_importance(find_model_file(best_id), feature_names)

    if importance.empty:
        st.info(
            "현재 최고 모델에서 model-based feature importance를 추출할 수 없어 "
            "단변량 통계 기반 importance proxy를 사용합니다."
        )
        display = uni.head(20)
    else:
        display = importance.merge(uni, on="feature", how="left").head(20)

    st.dataframe(format_metric_table(display), width="stretch", hide_index=True)

    if not display.empty:
        fig = px.bar(
            display.head(15),
            x="feature",
            y="importance_norm" if "importance_norm" in display else "importance_proxy",
            title="Top input variables",
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("중요 변수 vs 중요하지 않은 변수")
    if uni.empty:
        st.warning("입력 변수 통계 분석을 수행할 수 없습니다.")
        return

    top_features = uni.head(8)["feature"].tolist()
    low_features = uni.tail(8)["feature"].tolist()
    compare = pd.DataFrame(
        {
            "group": ["important"] * len(top_features) + ["low_importance"] * len(low_features),
            "feature": top_features + low_features,
        }
    ).merge(uni, on="feature", how="left")
    st.dataframe(format_metric_table(compare), width="stretch", hide_index=True)
    top_mean_effect = compare[compare["group"].eq("important")][
        "standardized_median_diff"
    ].abs().mean()
    low_mean_effect = compare[compare["group"].eq("low_importance")][
        "standardized_median_diff"
    ].abs().mean()
    top_missing = compare[compare["group"].eq("important")]["missing_rate"].mean()
    low_missing = compare[compare["group"].eq("low_importance")]["missing_rate"].mean()

    c1, c2 = st.columns(2)
    with c1:
        if not raw_df.empty:
            melted = raw_df.melt(
                id_vars="target",
                value_vars=top_features[:4],
                var_name="feature",
                value_name="value",
            )
            melted["status"] = melted["target"].map({0: "NORMAL", 1: "ABNORMAL"})
            fig = px.box(
                melted,
                x="feature",
                y="value",
                color="status",
                title="중요 변수 분포: NORMAL vs ABNORMAL",
            )
            st.plotly_chart(fig, width="stretch")
        elif {"normal_median", "abnormal_median"}.issubset(uni.columns):
            med = uni[uni["feature"].isin(top_features[:8])].melt(
                id_vars="feature",
                value_vars=["normal_median", "abnormal_median"],
                var_name="status",
                value_name="median",
            )
            fig = px.bar(
                med,
                x="feature",
                y="median",
                color="status",
                barmode="group",
                title="중요 변수 중앙값 비교: NORMAL vs ABNORMAL",
            )
            st.plotly_chart(fig, width="stretch")
    with c2:
        if not raw_df.empty:
            corr_cols = top_features[:8]
            corr = raw_df[corr_cols].corr()
            fig = px.imshow(corr, text_auto=".2f", title="중요 변수 상관관계")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Cloud 배포 환경에서는 원본 CSV를 제외하므로 상관관계 heatmap은 로컬 실행 시 표시됩니다.")

    insight_box(
        "분석 결과 해석 및 Trend",
        [
            f"중요 변수 그룹의 평균 표준화 중앙값 차이는 {top_mean_effect:.3f}, 낮은 중요도 그룹은 {low_mean_effect:.3f}입니다.",
            f"중요 변수 평균 결측률은 {top_missing:.2%}, 낮은 중요도 변수 평균 결측률은 {low_missing:.2%}입니다.",
            "중요 변수의 NORMAL/ABNORMAL 분포 차이가 크면 rolling/lag feature를 추가했을 때 성능 개선 가능성이 큽니다.",
            "중요도가 낮지만 결측률이 높은 변수는 `missing_drop_high` 또는 missing indicator 실험의 후보입니다.",
            "상관이 높은 중요 변수 묶음은 동일 설비 상태를 중복 측정할 수 있으므로, 개별 센서보다 rolling aggregate 해석이 더 안정적입니다.",
        ],
    )


def categorize_errors(preds: pd.DataFrame) -> pd.DataFrame:
    out = preds.copy()
    out["is_error"] = out["y_true"].ne(out["y_pred"])
    out["error_type"] = np.select(
        [
            out["y_true"].eq(1) & out["y_pred"].eq(0),
            out["y_true"].eq(0) & out["y_pred"].eq(1),
        ],
        ["false_negative", "false_positive"],
        default="correct",
    )
    out["margin"] = (out["y_proba"] - out["threshold"]).abs()
    out["signed_margin"] = out["y_proba"] - out["threshold"]
    return out


def window_around_timestamp(df: pd.DataFrame, timestamp: pd.Timestamp, minutes: int = 120) -> pd.DataFrame:
    start = timestamp - pd.Timedelta(minutes=minutes)
    end = timestamp + pd.Timedelta(minutes=minutes)
    return df[df["timestamp"].between(start, end)].copy()


def tab_error_analysis(artifacts: dict[str, pd.DataFrame]) -> None:
    st.subheader("오분류 데이터 심화 분석")
    metrics = artifacts["metrics"]
    oof = artifacts["oof"]
    august = artifacts["august"]
    event_summary = artifacts["event_summary"]
    error_windows = artifacts["error_windows"]
    leaderboard = metric_leaderboard(metrics)
    best_id = select_best_experiment(leaderboard)

    if oof.empty or best_id is None:
        st.warning("OOF 예측 결과가 없어 오분류 분석을 수행할 수 없습니다.")
        return

    preds = oof[oof["experiment_id"].eq(best_id)].copy()
    if preds.empty:
        st.warning("최고 실험 후보의 OOF 예측을 찾을 수 없습니다.")
        return

    preds["timestamp"] = pd.to_datetime(preds["timestamp"])
    errors = categorize_errors(preds)
    error_only = errors[errors["is_error"]].copy()

    c1, c2, c3 = st.columns(3)
    c1.metric("분석 대상 실험", best_id)
    c2.metric("오분류 수", f"{len(error_only):,}")
    c3.metric("오분류율", f"{len(error_only) / len(errors):.2%}")

    st.subheader("오분류 샘플")
    if error_only.empty:
        st.success("현재 threshold 기준 오분류가 없습니다.")
        return

    sample_mode = st.radio(
        "샘플링 방식",
        ["임계치에 가까운 아쉬운 오분류", "마진이 큰 확신형 오분류", "랜덤 오분류"],
        horizontal=True,
    )
    if sample_mode == "임계치에 가까운 아쉬운 오분류":
        sample = error_only.sort_values("margin").head(30)
    elif sample_mode == "마진이 큰 확신형 오분류":
        sample = error_only.sort_values("margin", ascending=False).head(30)
    else:
        sample = error_only.sample(min(30, len(error_only)), random_state=42)

    st.dataframe(
        format_metric_table(
            sample[
                [
                    "timestamp",
                    "protocol",
                    "fold",
                    "event_id",
                    "y_true",
                    "y_proba",
                    "threshold",
                    "y_pred",
                    "error_type",
                    "margin",
                ]
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("가까운 오분류 vs 큰 마진 오분류 비교")
    near = error_only.sort_values("margin").head(min(200, len(error_only)))
    far = error_only.sort_values("margin", ascending=False).head(min(200, len(error_only)))
    comparison = pd.DataFrame(
        {
            "group": ["near_threshold", "large_margin"],
            "n": [len(near), len(far)],
            "false_negative_rate": [
                near["error_type"].eq("false_negative").mean(),
                far["error_type"].eq("false_negative").mean(),
            ],
            "mean_probability": [near["y_proba"].mean(), far["y_proba"].mean()],
            "mean_margin": [near["margin"].mean(), far["margin"].mean()],
            "event_rows_rate": [near["event_id"].notna().mean(), far["event_id"].notna().mean()],
        }
    )
    st.dataframe(format_metric_table(comparison), width="stretch", hide_index=True)
    insight_box("오분류 Trend", error_trends(error_only, august))

    st.subheader("라벨링 오류 가능성 후보")
    label_candidates = error_only[error_only["error_type"].eq("false_positive")].copy()
    if not label_candidates.empty and not event_summary.empty:
        event_summary = event_summary.copy()
        event_summary["event_start"] = pd.to_datetime(event_summary["event_start"])

        def minutes_to_next_event(ts: pd.Timestamp) -> float:
            future = event_summary[event_summary["event_start"].ge(ts)]
            if future.empty:
                return np.nan
            return float((future["event_start"].min() - ts).total_seconds() / 60)

        label_candidates["minutes_to_next_event"] = label_candidates["timestamp"].apply(
            minutes_to_next_event
        )
        label_candidates["label_issue_reason"] = np.select(
            [
                label_candidates["minutes_to_next_event"].between(0, 180, inclusive="both"),
                label_candidates["minutes_to_next_event"].between(180, 1440, inclusive="right"),
                label_candidates["margin"].gt(label_candidates["margin"].quantile(0.9)),
            ],
            [
                "이상 이벤트 3시간 이내 선행 경고 가능성",
                "이상 이벤트 24시간 이내 약한 선행 신호 가능성",
                "정상 drift를 이상으로 오인했거나 라벨 경계 확인 필요",
            ],
            default="라벨 오류보다는 일반 false alarm 가능성",
        )
        candidate_cols = [
            "timestamp",
            "y_proba",
            "threshold",
            "margin",
            "minutes_to_next_event",
            "label_issue_reason",
        ]
        st.dataframe(
            format_metric_table(
                label_candidates.sort_values(
                    ["minutes_to_next_event", "margin"],
                    ascending=[True, False],
                    na_position="last",
                )[candidate_cols].head(30)
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("false positive 또는 event summary가 부족해 라벨링 오류 후보를 계산할 수 없습니다.")

    raw_df = load_sensor_sample()
    selected_ts = st.selectbox(
        "센서 추이를 볼 오분류 timestamp",
        sample["timestamp"].astype(str).tolist(),
    )
    selected_time = pd.to_datetime(selected_ts)
    top_features = univariate_feature_analysis().head(5)["feature"].tolist()
    if not raw_df.empty:
        window = window_around_timestamp(raw_df, selected_time, minutes=180)
    elif not error_windows.empty and "selected_error_timestamp" in error_windows:
        error_windows["selected_error_timestamp"] = pd.to_datetime(
            error_windows["selected_error_timestamp"]
        )
        error_windows["timestamp"] = pd.to_datetime(error_windows["timestamp"])
        window = error_windows[
            error_windows["selected_error_timestamp"].eq(selected_time)
        ].copy()
    else:
        window = pd.DataFrame()
    if not window.empty and top_features:
        melted = window.melt(
            id_vars=["timestamp", "machine_status", "target"],
            value_vars=top_features,
            var_name="feature",
            value_name="value",
        )
        fig = px.line(
            melted,
            x="timestamp",
            y="value",
            color="feature",
            line_dash="machine_status",
            title="선택한 오분류 전후 3시간 센서 추이",
        )
        fig.add_vline(x=selected_time, line_dash="dash")
        st.plotly_chart(fig, width="stretch")

    insight_box(
        "구체화된 라벨링 오류 가능성 점검",
        [
            "False positive가 다음 abnormal event 3시간 이내에 몰리면 일반 오탐보다 조기 이상 신호 후보로 분류합니다.",
            "False positive가 event와 멀고 August에서도 반복되면 정상 drift를 이상으로 오인한 가능성이 커서 threshold 또는 후처리 rule을 우선 검토합니다.",
            "큰 마진 false negative는 라벨 오류보다는 현재 feature window가 실패 패턴을 놓친 경우일 수 있어 120/180분 rolling window를 추가합니다.",
            "RECOVERING 시작/끝 주변에서 오류가 집중되면 운영 상태 전환 라벨이 실제 센서 변화보다 늦거나 빠른지 주변 3시간 window로 확인합니다.",
        ],
    )
    insight_box(
        "구체화된 모델 고도화 아이디어",
        [
            "near-threshold 오류 비중이 높으면 모델 교체보다 threshold policy, calibration, 최소 연속 감지 횟수 rule을 먼저 조정합니다.",
            "large-margin false negative가 많으면 rolling range, rolling std, lag difference, event 직전 30/60/180분 feature를 추가합니다.",
            "large-margin false positive가 event 직전에 많으면 current-state 모델과 별도로 early-warning target을 만들어 재평가합니다.",
            "August false alarm이 높으면 월별/시간 경과 drift feature를 추가하고, 정상기간 전용 false alarm constraint를 threshold 선택 기준에 넣습니다.",
        ],
    )


def main() -> None:
    st.title("Pump Sensor Failure Prediction Dashboard")
    st.caption(
        "Event-aware validation, August false alarm test, OOF predictions, and model improvement insights."
    )

    artifacts = load_artifacts()

    tab1, tab2, tab3 = st.tabs(
        ["실험 결과", "입력 변수 분석", "오분류 데이터 심화 분석"]
    )
    with tab1:
        tab_experiment_results(artifacts)
    with tab2:
        tab_feature_analysis(artifacts)
    with tab3:
        tab_error_analysis(artifacts)


if __name__ == "__main__":
    main()
