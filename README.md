# Pump Sensor Failure Prediction Dashboard

Streamlit dashboard for the Kaggle `nphantawee/pump-sensor-data` project.

The app summarizes:

- model experiment results,
- statistical validation,
- feature-level EDA,
- event-aware validation,
- August normal-only false alarm analysis,
- misclassification and model improvement insights.

## Streamlit Cloud

Use `app.py` as the app entry point.

The raw Kaggle CSV is intentionally excluded from GitHub because it is larger than GitHub's single-file limit. The dashboard uses precomputed report artifacts under `reports/` and saved model artifacts under `models/`.

## Local Run

```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Reproduce Experiments Locally

Download the Kaggle data first, then run:

```powershell
python -m src.experiment
python -m src.experiment --scope performance_lane
python -m src.generate_statistical_tests
python -m src.prepare_cloud_artifacts
```

The generated dashboard artifacts are saved under `reports/`.
