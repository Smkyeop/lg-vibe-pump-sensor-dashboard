from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = BASE_DIR / "reports"
OUT_PATH = BASE_DIR / "slides" / "pump_sensor_ai_presentation.html"


def pct(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value * 100:.1f}%"


def load_reports() -> dict[str, pd.DataFrame]:
    return {
        "metrics": pd.read_csv(REPORT_DIR / "experiment_results.csv"),
        "stats": pd.read_csv(REPORT_DIR / "statistical_tests.csv"),
        "events": pd.read_csv(REPORT_DIR / "event_level_results.csv"),
        "event_summary": pd.read_csv(REPORT_DIR / "event_summary.csv"),
        "features": pd.read_csv(REPORT_DIR / "feature_univariate_analysis.csv"),
        "august": pd.read_parquet(REPORT_DIR / "august_false_alarm_predictions.parquet"),
    }


def leaderboard(metrics: pd.DataFrame) -> pd.DataFrame:
    id_cols = [
        "experiment_id",
        "protocol",
        "model_name",
        "preprocessing_variant",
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


def build_payload() -> dict:
    reports = load_reports()
    lb = leaderboard(reports["metrics"])
    event_lb = lb[lb["protocol"].eq("event_aware")].copy()
    top_event = event_lb.sort_values("pr_auc", ascending=False).head(6)
    strat = lb[lb["protocol"].eq("stratified_oof")]

    best_event = top_event.iloc[0]
    strat_best = strat.sort_values("pr_auc", ascending=False).iloc[0]

    families = (
        reports["stats"]["test_family"].value_counts().reset_index()
        .rename(columns={"test_family": "family", "count": "count"})
    )
    significant = reports["stats"][
        reports["stats"]["significant_holm_0_05"].fillna(False)
        & reports["stats"]["practical_direction"].eq("improved")
    ]
    sig_by_family = (
        significant["test_family"].value_counts().reset_index()
        .rename(columns={"test_family": "family", "count": "count"})
    )

    feature_rank = reports["features"].sort_values(
        "importance_proxy", ascending=False
    ).head(10)
    event_summary = reports["event_summary"].copy()
    event_summary["event_start"] = pd.to_datetime(event_summary["event_start"]).dt.strftime(
        "%m-%d %H:%M"
    )

    august_rates = (
        reports["august"].groupby("experiment_id")["y_pred"].mean().reset_index()
        .rename(columns={"y_pred": "false_alarm_rate"})
        .sort_values("false_alarm_rate")
        .head(8)
    )

    model_effect = (
        event_lb.groupby(["model_name", "feature_variant"], as_index=False)
        .agg(pr_auc=("pr_auc", "mean"), f1=("f1_abnormal", "mean"), recall=("recall", "mean"))
        .sort_values("pr_auc", ascending=False)
        .head(8)
    )

    return {
        "kpis": {
            "experiments": int(reports["metrics"]["experiment_id"].nunique()),
            "statRows": int(len(reports["stats"])),
            "significant": int(len(significant)),
            "bestEventPRAUC": float(best_event["pr_auc"]),
            "bestEventF1": float(best_event["f1_abnormal"]),
            "bestEventRecall": float(best_event["recall"]),
            "bestEventPrecision": float(best_event["precision"]),
            "stratifiedBestPRAUC": float(strat_best["pr_auc"]),
            "augustFalseAlarmMin": float(august_rates["false_alarm_rate"].min()),
            "augustFalseAlarmMax": float(august_rates["false_alarm_rate"].max()),
            "events": int(len(reports["event_summary"])),
        },
        "topModels": top_event[
            [
                "experiment_id",
                "model_name",
                "feature_variant",
                "preprocessing_variant",
                "pr_auc",
                "f1_abnormal",
                "recall",
                "precision",
            ]
        ].round(4).to_dict("records"),
        "modelEffect": model_effect.round(4).to_dict("records"),
        "statsFamilies": families.to_dict("records"),
        "significantFamilies": sig_by_family.to_dict("records"),
        "features": feature_rank.round(4).to_dict("records"),
        "events": event_summary[
            ["event_id", "event_start", "duration_minutes", "n_rows"]
        ].round(2).to_dict("records"),
        "augustRates": august_rates.round(5).to_dict("records"),
        "messages": {
            "bestModel": f"{best_event['model_name']} + {best_event['feature_variant']}",
            "mainFinding": (
                f"Event-aware PR-AUC {best_event['pr_auc']:.3f}, "
                f"F1 {best_event['f1_abnormal']:.3f}, "
                f"August false alarm {august_rates['false_alarm_rate'].min() * 100:.2f}%~"
                f"{august_rates['false_alarm_rate'].max() * 100:.2f}%"
            ),
        },
    }


def build_html(payload: dict) -> str:
    data_json = json.dumps(payload, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Pump Sensor AI Analysis Deck</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.5.1"></script>
  <style>
    :root {{
      --bg: #070a12;
      --panel: rgba(255,255,255,.08);
      --panel-strong: rgba(255,255,255,.14);
      --line: rgba(255,255,255,.18);
      --text: #f5f7fb;
      --muted: #a9b4c7;
      --cyan: #31d7ff;
      --blue: #608bff;
      --violet: #a855f7;
      --pink: #ff5fa2;
      --orange: #ffb86b;
      --green: #5cf2a6;
      --danger: #ff6b6b;
    }}

    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background:
        radial-gradient(circle at 18% 18%, rgba(49,215,255,.18), transparent 28%),
        radial-gradient(circle at 80% 12%, rgba(168,85,247,.20), transparent 30%),
        radial-gradient(circle at 75% 82%, rgba(255,95,162,.16), transparent 26%),
        var(--bg);
      color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      overflow: hidden;
    }}

    .deck {{
      width: 100vw;
      height: 100vh;
      display: grid;
      place-items: center;
      perspective: 1600px;
    }}

    .slide {{
      position: absolute;
      width: min(96vw, 1600px);
      aspect-ratio: 16 / 9;
      padding: 52px;
      border: 1px solid var(--line);
      border-radius: 34px;
      background:
        linear-gradient(135deg, rgba(255,255,255,.13), rgba(255,255,255,.04)),
        rgba(7,10,18,.86);
      box-shadow: 0 40px 120px rgba(0,0,0,.55);
      backdrop-filter: blur(20px);
      opacity: 0;
      transform: translateX(90px) rotateY(-18deg) scale(.92);
      transition: opacity .65s ease, transform .65s cubic-bezier(.22,1,.36,1);
      overflow: hidden;
    }}

    .slide.active {{
      opacity: 1;
      transform: translateX(0) rotateY(0) scale(1);
      z-index: 3;
    }}

    .slide.prev {{
      opacity: .18;
      transform: translateX(-120px) rotateY(22deg) scale(.86);
      z-index: 1;
    }}

    .slide.next {{
      opacity: .10;
      transform: translateX(120px) rotateY(-22deg) scale(.86);
      z-index: 1;
    }}

    .orb {{
      position: absolute;
      width: 280px;
      height: 280px;
      border-radius: 50%;
      filter: blur(12px);
      opacity: .28;
      animation: float 7s ease-in-out infinite alternate;
    }}
    .orb.one {{ right: -80px; top: -80px; background: var(--cyan); }}
    .orb.two {{ left: -90px; bottom: -110px; background: var(--violet); animation-delay: -2s; }}
    @keyframes float {{
      from {{ transform: translate3d(0, 0, 0) scale(1); }}
      to {{ transform: translate3d(-20px, 34px, 0) scale(1.14); }}
    }}

    .eyebrow {{
      color: var(--cyan);
      text-transform: uppercase;
      letter-spacing: .18em;
      font-weight: 800;
      font-size: 14px;
      margin-bottom: 18px;
    }}
    h1 {{
      font-size: clamp(44px, 6.2vw, 92px);
      line-height: .96;
      letter-spacing: -0.06em;
      margin: 0 0 22px;
      max-width: 1050px;
    }}
    h2 {{
      font-size: clamp(34px, 4.4vw, 64px);
      letter-spacing: -0.045em;
      margin: 0 0 18px;
    }}
    h3 {{ margin: 0 0 10px; font-size: 22px; }}
    p {{ color: var(--muted); font-size: 21px; line-height: 1.55; max-width: 980px; }}
    .accent {{ color: var(--cyan); }}
    .pink {{ color: var(--pink); }}
    .green {{ color: var(--green); }}
    .orange {{ color: var(--orange); }}

    .grid {{ display: grid; gap: 22px; }}
    .cols-2 {{ grid-template-columns: 1.05fr .95fr; }}
    .cols-3 {{ grid-template-columns: repeat(3, 1fr); }}
    .cols-4 {{ grid-template-columns: repeat(4, 1fr); }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 24px;
      padding: 24px;
      position: relative;
      overflow: hidden;
    }}
    .card::before {{
      content: "";
      position: absolute;
      inset: 0;
      background: linear-gradient(90deg, rgba(49,215,255,.08), transparent 50%, rgba(168,85,247,.07));
      pointer-events: none;
    }}
    .metric {{ font-size: 46px; font-weight: 900; letter-spacing: -0.04em; }}
    .label {{ color: var(--muted); font-size: 15px; text-transform: uppercase; letter-spacing: .08em; }}
    .note {{ font-size: 16px; color: var(--muted); }}
    .chartbox {{ height: 330px; }}
    .wide-chart {{ height: 430px; }}
    .storyline {{
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 16px;
      margin-top: 42px;
    }}
    .step {{
      min-height: 150px;
      border-radius: 22px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,.06);
      padding: 20px;
      transform: translateY(30px);
      opacity: 0;
      animation: rise .7s ease forwards;
    }}
    .active .step:nth-child(2) {{ animation-delay: .1s; }}
    .active .step:nth-child(3) {{ animation-delay: .2s; }}
    .active .step:nth-child(4) {{ animation-delay: .3s; }}
    .active .step:nth-child(5) {{ animation-delay: .4s; }}
    @keyframes rise {{ to {{ transform: translateY(0); opacity: 1; }} }}

    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 15px;
    }}
    th, td {{
      text-align: left;
      padding: 12px 14px;
      border-bottom: 1px solid rgba(255,255,255,.12);
    }}
    th {{ color: var(--cyan); font-size: 12px; text-transform: uppercase; letter-spacing: .12em; }}

    .nav {{
      position: fixed;
      left: 50%;
      bottom: 22px;
      transform: translateX(-50%);
      display: flex;
      gap: 10px;
      z-index: 10;
      padding: 10px 14px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: rgba(7,10,18,.72);
      backdrop-filter: blur(14px);
    }}
    .dot {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
      border: 1px solid rgba(255,255,255,.5);
      background: transparent;
      cursor: pointer;
    }}
    .dot.active {{ background: var(--cyan); border-color: var(--cyan); box-shadow: 0 0 18px var(--cyan); }}
    .progress {{
      position: fixed;
      left: 0;
      top: 0;
      height: 4px;
      width: 0%;
      background: linear-gradient(90deg, var(--cyan), var(--pink));
      z-index: 20;
      transition: width .35s ease;
    }}
    .hint {{
      position: fixed;
      right: 28px;
      bottom: 24px;
      color: rgba(255,255,255,.55);
      z-index: 11;
      font-size: 13px;
    }}
    .split-title {{ display: flex; align-items: end; justify-content: space-between; gap: 24px; }}
    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 13px;
      border-radius: 999px;
      background: rgba(49,215,255,.12);
      border: 1px solid rgba(49,215,255,.35);
      color: #caf6ff;
      font-size: 14px;
      font-weight: 700;
    }}
  </style>
</head>
<body>
  <div class="progress" id="progress"></div>
  <main class="deck" id="deck">
    <section class="slide active" data-title="opening">
      <div class="orb one"></div><div class="orb two"></div>
      <div class="eyebrow">Smart Factory AI Project</div>
      <h1>Pump Sensor Failure Prediction<br><span class="accent">from EDA to Evidence</span></h1>
      <p>제조 설비 센서 데이터를 기반으로 이상 상태를 예측하고, event-aware validation과 통계검증으로 “잘 맞는 것처럼 보이는 모델”이 아니라 실제 운영에 가까운 모델을 선별했습니다.</p>
      <div class="grid cols-4" style="margin-top:48px">
        <div class="card"><div class="metric" id="kpi-exp"></div><div class="label">Experiments</div></div>
        <div class="card"><div class="metric" id="kpi-events"></div><div class="label">Abnormal Events</div></div>
        <div class="card"><div class="metric" id="kpi-pr"></div><div class="label">Best Event PR-AUC</div></div>
        <div class="card"><div class="metric" id="kpi-sig"></div><div class="label">Significant Results</div></div>
      </div>
    </section>

    <section class="slide" data-title="why">
      <div class="split-title">
        <div><div class="eyebrow">Problem Framing</div><h2>마지막 20% holdout은 실패했다</h2></div>
        <span class="badge">August = normal-only test</span>
      </div>
      <div class="grid cols-2" style="margin-top:28px">
        <div>
          <p>시간순 마지막 구간인 8월에는 ABNORMAL이 0건이었습니다. 따라서 단순 holdout은 recall/F1/PR-AUC 검증에 부적합했고, 대신 abnormal event 중심 검증으로 바꿨습니다.</p>
          <div class="storyline">
            <div class="step"><h3>01 EDA</h3><span class="note">라벨 분포와 결측 탐색</span></div>
            <div class="step"><h3>02 Event</h3><span class="note">7개 이상 이벤트 추출</span></div>
            <div class="step"><h3>03 CV</h3><span class="note">Stratified + event-aware</span></div>
            <div class="step"><h3>04 Model</h3><span class="note">LightGBM + lag/rolling</span></div>
            <div class="step"><h3>05 Evidence</h3><span class="note">Wilcoxon, McNemar, bootstrap</span></div>
          </div>
        </div>
        <div class="card chartbox"><canvas id="eventDurationChart"></canvas></div>
      </div>
    </section>

    <section class="slide" data-title="leaderboard">
      <div class="eyebrow">Experiment Results</div>
      <h2>LightGBM + lag feature가 event-aware 기준 1위</h2>
      <div class="grid cols-2" style="margin-top:24px">
        <div class="card wide-chart"><canvas id="modelChart"></canvas></div>
        <div class="card">
          <h3>Top event-aware candidates</h3>
          <table id="topModelTable"></table>
        </div>
      </div>
    </section>

    <section class="slide" data-title="protocol-gap">
      <div class="eyebrow">Validation Reality Check</div>
      <h2>Stratified CV는 거의 완벽하지만, event-aware가 더 현실적이다</h2>
      <div class="grid cols-3" style="margin-top:28px">
        <div class="card"><div class="metric" id="kpi-strat"></div><div class="label">Best Stratified PR-AUC</div><p class="note">분포가 섞인 CV라 과대평가 가능성이 큽니다.</p></div>
        <div class="card"><div class="metric" id="kpi-event"></div><div class="label">Best Event PR-AUC</div><p class="note">이상 이벤트 단위 검증이라 운영 상황에 더 가깝습니다.</p></div>
        <div class="card"><div class="metric" id="kpi-fa"></div><div class="label">August False Alarm</div><p class="note">정상-only 월에서 경보 안정성을 확인합니다.</p></div>
      </div>
      <div class="card chartbox" style="margin-top:24px"><canvas id="modelEffectChart"></canvas></div>
    </section>

    <section class="slide" data-title="statistics">
      <div class="eyebrow">Statistical Validation</div>
      <h2>성능 개선은 metric뿐 아니라 error pattern에서도 확인됐다</h2>
      <div class="grid cols-2" style="margin-top:24px">
        <div class="card chartbox"><canvas id="statsFamilyChart"></canvas></div>
        <div class="card chartbox"><canvas id="significantChart"></canvas></div>
      </div>
      <div class="grid cols-3" style="margin-top:22px">
        <div class="card"><h3>Wilcoxon</h3><p class="note">Fold별 metric 차이를 paired test로 비교. fold 수가 작아 보수적으로 해석.</p></div>
        <div class="card"><h3>McNemar</h3><p class="note">같은 timestamp에서 어느 모델이 더 맞혔는지 error pattern 비교.</p></div>
        <div class="card"><h3>Bootstrap CI</h3><p class="note">OOF 예측 재표본추출로 개선폭의 불확실성을 확인.</p></div>
      </div>
    </section>

    <section class="slide" data-title="features">
      <div class="eyebrow">Feature Signals</div>
      <h2>중요 센서는 NORMAL과 ABNORMAL의 분포가 다르다</h2>
      <div class="grid cols-2" style="margin-top:24px">
        <div class="card wide-chart"><canvas id="featureChart"></canvas></div>
        <div class="card">
          <h3>해석</h3>
          <p>중앙값 차이가 큰 센서는 현 상태 feature만으로도 이상 상태와 관련된 신호를 갖고 있습니다. 여기에 lag/rolling feature를 붙이면 “고장 전 변화량”까지 잡을 수 있습니다.</p>
          <p class="note">중요도가 낮지만 결측률이 높은 변수는 drop 또는 missing indicator 실험 후보입니다.</p>
        </div>
      </div>
    </section>

    <section class="slide" data-title="false-alarm">
      <div class="eyebrow">Operational Reliability</div>
      <h2>August 정상 기간에서 false alarm은 낮게 유지됐다</h2>
      <div class="grid cols-2" style="margin-top:24px">
        <div class="card wide-chart"><canvas id="augustChart"></canvas></div>
        <div class="card">
          <h3>운영 관점</h3>
          <p>정상-only 기간에서 false alarm이 높으면 현장에서는 모델을 신뢰하기 어렵습니다. 현재 후보들은 낮은 false alarm 범위를 보여 threshold tuning과 post-processing으로 운영화 가능성이 있습니다.</p>
          <p class="note">다음 단계: 연속 3회 이상 감지 rule, 시간대별 threshold, early-warning target 비교.</p>
        </div>
      </div>
    </section>

    <section class="slide" data-title="roadmap">
      <div class="orb one"></div><div class="orb two"></div>
      <div class="eyebrow">Next Model Plan</div>
      <h2>이제 모델 고도화는 “더 복잡하게”가 아니라 “더 근거 있게”</h2>
      <div class="grid cols-3" style="margin-top:34px">
        <div class="card"><h3>1. Threshold</h3><p class="note">near-threshold 오류가 많으면 calibration과 threshold policy부터 조정합니다.</p></div>
        <div class="card"><h3>2. Early warning</h3><p class="note">false positive가 event 직전에 몰리면 오탐이 아니라 조기 경보 후보입니다.</p></div>
        <div class="card"><h3>3. Longer windows</h3><p class="note">large-margin false negative는 120/180분 rolling window로 보완합니다.</p></div>
      </div>
      <p style="margin-top:38px">최종 선택 기준은 <span class="green">event recall</span>, <span class="accent">time-to-detection</span>, <span class="pink">August false alarm</span>, 그리고 통계검증을 함께 만족하는 모델입니다.</p>
    </section>
  </main>
  <div class="nav" id="nav"></div>
  <div class="hint">← / → 이동 · 숫자 키로 점프 · Space 다음</div>

  <script>
    const DATA = {data_json};
    const slides = [...document.querySelectorAll('.slide')];
    const nav = document.getElementById('nav');
    let index = 0;
    const charts = {{}};
    const palette = ['#31d7ff', '#a855f7', '#ff5fa2', '#ffb86b', '#5cf2a6', '#608bff'];

    function fmtPct(v, digits=1) {{ return (v * 100).toFixed(digits) + '%'; }}
    function shortId(id) {{ return String(id).replace('lightgbm_', 'lgbm_').replace('dummy_classifier_', 'dummy_').slice(0, 16); }}

    function setKPIs() {{
      document.getElementById('kpi-exp').textContent = DATA.kpis.experiments;
      document.getElementById('kpi-events').textContent = DATA.kpis.events;
      document.getElementById('kpi-pr').textContent = fmtPct(DATA.kpis.bestEventPRAUC);
      document.getElementById('kpi-sig').textContent = DATA.kpis.significant;
      document.getElementById('kpi-strat').textContent = fmtPct(DATA.kpis.stratifiedBestPRAUC);
      document.getElementById('kpi-event').textContent = fmtPct(DATA.kpis.bestEventPRAUC);
      document.getElementById('kpi-fa').textContent = fmtPct(DATA.kpis.augustFalseAlarmMax, 2);
    }}

    function makeChart(id, config) {{
      if (charts[id]) return;
      const ctx = document.getElementById(id);
      if (!ctx || !window.Chart) return;
      charts[id] = new Chart(ctx, config);
    }}

    function baseOptions(title) {{
      return {{
        responsive: true,
        maintainAspectRatio: false,
        animation: {{ duration: 900, easing: 'easeOutQuart' }},
        plugins: {{
          legend: {{ labels: {{ color: '#dce7ff' }} }},
          title: {{ display: true, text: title, color: '#f5f7fb', font: {{ size: 16, weight: 'bold' }} }}
        }},
        scales: {{
          x: {{ ticks: {{ color: '#a9b4c7' }}, grid: {{ color: 'rgba(255,255,255,.08)' }} }},
          y: {{ ticks: {{ color: '#a9b4c7' }}, grid: {{ color: 'rgba(255,255,255,.08)' }}, beginAtZero: true }}
        }}
      }};
    }}

    function renderCharts() {{
      makeChart('eventDurationChart', {{
        type: 'bar',
        data: {{
          labels: DATA.events.map(e => 'Event ' + e.event_id + '\\n' + e.event_start),
          datasets: [{{ label: 'Duration (minutes)', data: DATA.events.map(e => e.duration_minutes), backgroundColor: palette[1] }}]
        }},
        options: baseOptions('Abnormal event duration')
      }});

      makeChart('modelChart', {{
        type: 'bar',
        data: {{
          labels: DATA.topModels.map(m => shortId(m.experiment_id)),
          datasets: [
            {{ label: 'PR-AUC', data: DATA.topModels.map(m => m.pr_auc), backgroundColor: '#31d7ff' }},
            {{ label: 'F1', data: DATA.topModels.map(m => m.f1_abnormal), backgroundColor: '#ff5fa2' }},
            {{ label: 'Recall', data: DATA.topModels.map(m => m.recall), backgroundColor: '#5cf2a6' }}
          ]
        }},
        options: baseOptions('Top event-aware model metrics')
      }});

      makeChart('modelEffectChart', {{
        type: 'line',
        data: {{
          labels: DATA.modelEffect.map(m => m.model_name + ' / ' + m.feature_variant),
          datasets: [
            {{ label: 'PR-AUC', data: DATA.modelEffect.map(m => m.pr_auc), borderColor: '#31d7ff', backgroundColor: 'rgba(49,215,255,.14)', tension: .35, fill: true }},
            {{ label: 'Recall', data: DATA.modelEffect.map(m => m.recall), borderColor: '#5cf2a6', backgroundColor: 'rgba(92,242,166,.10)', tension: .35 }}
          ]
        }},
        options: baseOptions('Method trend by model and feature')
      }});

      makeChart('statsFamilyChart', {{
        type: 'doughnut',
        data: {{
          labels: DATA.statsFamilies.map(x => x.family),
          datasets: [{{ data: DATA.statsFamilies.map(x => x.count), backgroundColor: palette }}]
        }},
        options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ position: 'right', labels: {{ color: '#dce7ff' }} }}, title: {{ display: true, text: 'Statistical test coverage', color: '#f5f7fb' }} }} }}
      }});

      makeChart('significantChart', {{
        type: 'bar',
        data: {{
          labels: DATA.significantFamilies.map(x => x.family),
          datasets: [{{ label: 'Significant improved', data: DATA.significantFamilies.map(x => x.count), backgroundColor: '#5cf2a6' }}]
        }},
        options: baseOptions('Holm-significant improvements')
      }});

      makeChart('featureChart', {{
        type: 'bar',
        data: {{
          labels: DATA.features.map(f => f.feature),
          datasets: [{{ label: 'Importance proxy', data: DATA.features.map(f => f.importance_proxy), backgroundColor: '#ffb86b' }}]
        }},
        options: baseOptions('Top feature distribution shift')
      }});

      makeChart('augustChart', {{
        type: 'bar',
        data: {{
          labels: DATA.augustRates.map(a => shortId(a.experiment_id)),
          datasets: [{{ label: 'False alarm rate', data: DATA.augustRates.map(a => a.false_alarm_rate), backgroundColor: '#608bff' }}]
        }},
        options: baseOptions('August normal-only false alarm rate')
      }});
    }}

    function renderTable() {{
      const rows = DATA.topModels.map(m => `
        <tr>
          <td>${{shortId(m.experiment_id)}}</td>
          <td>${{m.model_name}}</td>
          <td>${{m.feature_variant}}</td>
          <td>${{fmtPct(m.pr_auc)}}</td>
          <td>${{fmtPct(m.f1_abnormal)}}</td>
          <td>${{fmtPct(m.recall)}}</td>
        </tr>`).join('');
      document.getElementById('topModelTable').innerHTML = `
        <thead><tr><th>ID</th><th>Model</th><th>Feature</th><th>PR-AUC</th><th>F1</th><th>Recall</th></tr></thead>
        <tbody>${{rows}}</tbody>`;
    }}

    function update() {{
      slides.forEach((s, i) => {{
        s.classList.toggle('active', i === index);
        s.classList.toggle('prev', i === index - 1);
        s.classList.toggle('next', i === index + 1);
      }});
      [...nav.children].forEach((d, i) => d.classList.toggle('active', i === index));
      document.getElementById('progress').style.width = ((index + 1) / slides.length * 100) + '%';
      setTimeout(renderCharts, 120);
    }}

    function go(i) {{
      index = Math.max(0, Math.min(slides.length - 1, i));
      update();
    }}

    slides.forEach((_, i) => {{
      const dot = document.createElement('button');
      dot.className = 'dot';
      dot.title = `Slide ${{i + 1}}`;
      dot.onclick = () => go(i);
      nav.appendChild(dot);
    }});

    document.addEventListener('keydown', (e) => {{
      if (e.key === 'ArrowRight' || e.key === ' ') go(index + 1);
      if (e.key === 'ArrowLeft') go(index - 1);
      if (/^[1-9]$/.test(e.key)) go(Number(e.key) - 1);
    }});

    document.addEventListener('click', (e) => {{
      if (e.target.closest('.dot')) return;
      if (e.clientX > window.innerWidth * .82) go(index + 1);
      if (e.clientX < window.innerWidth * .18) go(index - 1);
    }});

    setKPIs();
    renderTable();
    update();
  </script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(build_html(payload), encoding="utf-8")
    print(OUT_PATH)


if __name__ == "__main__":
    main()
