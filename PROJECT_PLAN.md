# Pump Sensor Failure Prediction: Experiment Plan

## 1. Dataset And Problem Definition

- Kaggle ref: `nphantawee/pump-sensor-data`
- Local path: `data/pump-sensor-data/sensor.csv`
- Shape: 220,320 rows x 55 columns
- Period: 2018-04-01 00:00:00 to 2018-08-31 23:59:00
- Label: `machine_status`
  - `NORMAL`: 205,836
  - `RECOVERING`: 14,477
  - `BROKEN`: 7

The main supervised task is binary machine-state classification:

- Negative class: `NORMAL`
- Positive class: `ABNORMAL` = `RECOVERING` or `BROKEN`

Direct 3-class modeling is not the first target because `BROKEN` has only 7 rows. Treat 3-class modeling as an analysis-only extension after the binary model is stable. The second-stage modeling target is an early-warning task: predict whether the pump will enter an abnormal state in the next 30, 60, or 180 minutes.

## 2. Project Philosophy

The project should not jump directly to the strongest model. It should start with a reproducible baseline and then strengthen one dimension at a time:

1. Confirm data quality through EDA.
2. Build a minimal baseline.
3. Compare preprocessing choices.
4. Compare feature sets.
5. Compare imbalance handling strategies.
6. Compare model families and hyperparameters.
7. Validate whether improvements are statistically meaningful.
8. Explain false positives and false negatives.

Accuracy is not a primary metric because a model can look strong by mostly predicting `NORMAL`.

## 3. EDA Questions That Drive Modeling Choices

EDA should answer the following questions before model tuning begins:

1. How long and how frequent are abnormal periods?
2. Are abnormal periods isolated points, contiguous blocks, or recovery sequences?
3. Which sensors have high missingness or flatline behavior?
4. Do missing values themselves indicate machine state?
5. Are there sensors with impossible values, sudden spikes, or sustained drift?
6. Are there sensor patterns before abnormal periods that support early-warning modeling?
7. Is performance stable by month, week, or operating period?

Required EDA outputs:

- Label distribution and abnormal rate by time period.
- Missing rate by sensor and by time.
- Sensor trend plots around abnormal windows.
- Distribution summaries by label: median, IQR, p1, p99.
- Correlation, mutual information, or univariate PR-AUC by sensor.
- Duplicate timestamp and sampling interval checks.
- Sensor flatline checks using rolling standard deviation.

EDA decisions must be translated into experiment variants rather than one fixed preprocessing choice.

## 4. Validation Protocols

Use two validation protocols and compare them directly.

### Protocol A: 5-Fold Stratified CV With OOF

- Use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Generate out-of-fold predictions for every training row.
- Purpose: clean model comparison under the user's requested 5-fold stratified CV setup.
- Caveat: because the data is time-series, this can leak future-like distributional information into model selection.

### Protocol B: Event-Aware Validation

- Sort data by `timestamp`.
- Extract contiguous abnormal windows as `event_id`.
- Build validation folds from abnormal events plus surrounding normal windows.
- Train each fold only on rows before that validation event window.
- Use August 2018 separately as a normal-only false alarm test because it contains no abnormal rows.
- Purpose: estimate event detection performance while avoiding the unusable last-20% holdout issue.

Protocol B is the primary decision protocol. Protocol A remains useful because it reveals how much ordinary stratified CV may overestimate performance.

### OOF And Test Policy

- OOF predictions are used for model comparison, threshold selection, calibration checks, and statistical tests.
- The August false alarm test is evaluated after the candidate model family and thresholding rule are selected.
- No imputer, scaler, sampler, clipping bound, feature selector, or threshold may be fit on validation or test data.

## 5. Target Definitions

### Current-State Classification

```text
y_current = 1 if machine_status in ["RECOVERING", "BROKEN"] else 0
```

This is the first project target because labels are directly available and easy to explain.

### Early-Warning Classification

Create additional targets:

```text
y_warning_30 = 1 if an abnormal state appears within the next 30 minutes
y_warning_60 = 1 if an abnormal state appears within the next 60 minutes
y_warning_180 = 1 if an abnormal state appears within the next 180 minutes
```

Rows already in `ABNORMAL` can either be excluded from early-warning training or treated as a separate state. The preferred first implementation is to train early-warning models only on currently normal rows.

## 6. Preprocessing Experiment Grid

### Base Cleaning

Always apply:

- Parse `timestamp` as datetime.
- Sort by `timestamp`.
- Drop `Unnamed: 0`.
- Drop or separately flag duplicated timestamps if found.
- Drop `sensor_15` because it is 100% missing.

### Missing Value Variants

| Variant | Method | Why It Matters |
|---|---|---|
| `missing_median` | Median imputation per sensor | Simple baseline, stable for tree models |
| `missing_ffill_median` | Forward fill, then median fallback | Respects time-series continuity |
| `missing_indicator` | Median imputation plus missing flags | Tests whether missingness is predictive |
| `missing_drop_high` | Drop `sensor_50` and optionally `sensor_51` | Tests whether high-missing sensors add noise |

Known missingness from initial profile:

- `sensor_15`: 100.00%
- `sensor_50`: 34.96%
- `sensor_51`: 6.98%
- `sensor_00`: 4.63%

### Outlier Variants

| Variant | Method | Notes |
|---|---|---|
| `outlier_none` | No clipping | Preferred baseline for tree models |
| `outlier_p01_p99` | Clip using train-fold p1 and p99 | Robust default for spiky sensors |
| `outlier_iqr` | Clip outside Q1 - 3 IQR and Q3 + 3 IQR | Less aggressive than 1.5 IQR |
| `outlier_robust_scaled` | Robust scaling for linear models | Use only with models that need scaling |

Outlier thresholds must be learned inside each training fold only.

## 7. Feature Engineering Experiment Grid

| Variant | Features | Expected Benefit |
|---|---|---|
| `feature_raw` | Current sensor values only | Minimal baseline |
| `feature_lag` | 1, 5, 10 minute lag values | Captures short-term changes |
| `feature_rolling_basic` | Rolling mean/std over 5, 30, 60 minutes | Captures operating stability |
| `feature_rolling_extreme` | Rolling min/max/range over 5, 30, 60 minutes | Captures spikes and drops |
| `feature_delta` | First differences and percent changes | Captures abrupt transitions |
| `feature_time` | Hour, day-of-week, elapsed time | Checks periodic effects |

All rolling and lag features must use past values only. Rolling windows should be computed before CV splitting only if the implementation guarantees no future-looking calculations; otherwise compute them inside a time-aware feature pipeline.

## 8. Imbalanced Data Experiment Grid

The positive class is much smaller than the normal class, and `BROKEN` is extremely rare. Compare these strategies:

| Variant | Method | Scope |
|---|---|---|
| `imbalance_none` | No sampling | Baseline |
| `imbalance_weighted` | `class_weight="balanced"` or `scale_pos_weight` | Strong default for tree boosting |
| `imbalance_under` | Random undersampling of `NORMAL` | Fast but can discard useful normal patterns |
| `imbalance_smote` | SMOTE inside train folds only | May help linear models; risky for time-series |
| `imbalance_borderline_smote` | BorderlineSMOTE inside train folds only | Focuses on hard boundary cases |
| `imbalance_threshold` | Tune probability threshold on OOF | Often more reliable than synthetic samples |

Sampling must be applied only within each training fold. Never apply SMOTE before CV splitting.

## 9. Model Families And Hyperparameters

### Baselines

| Model | Purpose |
|---|---|
| `DummyClassifier` | Minimum reference point |
| `LogisticRegression` | Interpretable linear baseline |
| `RandomForestClassifier` | Nonlinear baseline with feature importance |
| `HistGradientBoostingClassifier` | Strong sklearn-only gradient boosting baseline |

### Main Models

LightGBM:

- `n_estimators`: 300, 600, 1000
- `learning_rate`: 0.01, 0.03, 0.05, 0.1
- `num_leaves`: 15, 31, 63, 127
- `max_depth`: -1, 5, 8, 12
- `min_child_samples`: 20, 50, 100, 200
- `subsample`: 0.7, 0.85, 1.0
- `colsample_bytree`: 0.7, 0.85, 1.0
- `reg_alpha`: 0, 0.1, 1.0
- `reg_lambda`: 0, 0.1, 1.0, 5.0
- `scale_pos_weight`: derived from fold class ratio, plus 0.5x and 2.0x variants

XGBoost:

- `n_estimators`: 300, 600, 1000
- `learning_rate`: 0.01, 0.03, 0.05, 0.1
- `max_depth`: 3, 5, 7, 9
- `min_child_weight`: 1, 5, 10, 20
- `subsample`: 0.7, 0.85, 1.0
- `colsample_bytree`: 0.7, 0.85, 1.0
- `gamma`: 0, 0.1, 1.0
- `reg_alpha`: 0, 0.1, 1.0
- `reg_lambda`: 1.0, 3.0, 5.0
- `scale_pos_weight`: derived from fold class ratio, plus 0.5x and 2.0x variants

### Search Strategy

1. Stage 0: Dummy and simple baselines.
2. Stage 1: Small grid on preprocessing and feature variants with one stable model.
3. Stage 2: RandomizedSearch or Optuna with 30 trials for LightGBM and XGBoost.
4. Stage 3: Narrow search around the top 3 configurations.
5. Stage 4: Final protocol comparison and holdout evaluation.

Use the same fold definitions, random seed, and metric suite for all comparable experiments.

## 10. Metrics

Primary metrics:

- PR-AUC
- F1 for `ABNORMAL`
- Recall at fixed precision
- Precision at fixed recall
- Balanced accuracy
- Event recall
- Time-to-detection
- False alarms per day on August

Secondary metrics:

- ROC-AUC
- Precision
- Recall
- Specificity
- Brier score
- Confusion matrix

Threshold policy:

- Default threshold 0.5 is only a reference.
- Select operating thresholds from OOF predictions.
- Candidate policies:
  - Maximize F1.
  - Maximize recall subject to precision >= 0.30.
  - Maximize precision subject to recall >= 0.80.
- Apply the selected threshold unchanged to the final holdout test.

## 11. Statistical Validation

Use statistical tests to decide whether an apparent improvement is meaningful.

### Paired Fold Tests

- Compare fold-level metrics between two models using Wilcoxon signed-rank test.
- Use this for PR-AUC, F1, recall, precision, and balanced accuracy.
- Report p-value, effect size, and direction of change.

### OOF Prediction Tests

- Use bootstrap confidence intervals for PR-AUC, F1, recall, precision, and recall at fixed precision.
- Use stratified bootstrap resampling where possible.
- Use at least 1,000 bootstrap samples for final comparisons.

### Error Pattern Tests

- Use McNemar test to compare paired classification errors between two models at a fixed threshold.
- This is useful when two models have similar PR-AUC but different false-negative behavior.

### Multiple Comparisons

Many preprocessing, sampling, and hyperparameter variants will be tested. Control false discoveries:

- Use Holm correction for a small number of planned pairwise tests.
- Use Benjamini-Hochberg FDR correction for broader exploratory comparisons.
- Report both raw and adjusted p-values.

### Practical Significance

Treat a model as truly better only if:

1. It improves the primary metric on Protocol B.
2. Event recall and time-to-detection improve or remain operationally acceptable.
3. The improvement is statistically defensible after correction.
4. False negatives do not increase in operationally dangerous periods.

## 12. Misclassification Analysis

Analyze false positives and false negatives after each major model stage.

False negatives:

- Check whether abnormal periods begin too abruptly.
- Inspect sensor trends 30, 60, and 180 minutes before the missed event.
- Compare missed events by month and operating period.
- Identify sensors with abnormal drift that the model ignored.

False positives:

- Check whether they occur near recovery periods.
- Determine whether they are early but unlabeled warnings.
- Inspect whether missingness or clipping caused false alarms.
- Compare confidence scores and calibration.

Required outputs:

- False-positive and false-negative tables with timestamp.
- Sensor plots around representative errors.
- Feature importance or SHAP summaries for top models.
- Error counts by month, day, and abnormal-window proximity.

## 13. Streamlit Dashboard Plan

Dashboard sections:

1. Data Overview
   - Row count, date range, sensor count, label distribution.
2. EDA
   - Missingness, outliers, sensor trends, abnormal windows.
3. Experiment Leaderboard
   - Protocol A and Protocol B results side by side.
   - Model, preprocessing, feature, sampling, and threshold configuration.
4. Statistical Validation
   - Baseline comparison, raw p-value, adjusted p-value, effect size, bootstrap CI.
5. Threshold Explorer
   - Precision-recall curve.
   - Threshold slider.
   - Confusion matrix at selected threshold.
6. Misclassification Analysis
   - False positives and false negatives.
   - Sensor windows around selected cases.
   - Feature importance or SHAP plots.

## 14. Experiment Tracking Artifacts

Recommended project structure:

```text
day3/
  data/
    pump-sensor-data/
      sensor.csv
  notebooks/
    01_eda.ipynb
    02_baseline_modeling.ipynb
    03_experiment_review.ipynb
  experiments/
    experiment_config.yaml
  src/
    data.py
    features.py
    pipelines.py
    experiment.py
    metrics.py
    stat_tests.py
  reports/
    figures/
    experiment_results.csv
    oof_predictions.parquet
    august_false_alarm_predictions.parquet
    event_level_results.csv
    statistical_tests.csv
  models/
  app.py
```

Each experiment row should include:

- `experiment_id`
- `protocol`
- `target_definition`
- `preprocessing_variant`
- `feature_variant`
- `sampling_variant`
- `model_name`
- `hyperparameters`
- `fold`
- `seed`
- metric values
- model artifact path
- OOF prediction path

## 15. Recommended Execution Order

1. Build EDA notebook and confirm label/window behavior.
2. Implement target creation for current-state binary classification.
3. Implement Protocol A and Protocol B splits.
4. Run Dummy, Logistic Regression, Random Forest, and HistGradientBoosting baselines.
5. Compare missing-value and outlier strategies with one stable model.
6. Add lag and rolling features.
7. Compare imbalance strategies.
8. Run LightGBM and XGBoost hyperparameter search.
9. Run statistical tests against the best baseline.
10. Evaluate the selected model on August normal-only false alarm test.
11. Build Streamlit dashboard from saved reports.
12. Extend to early-warning targets.

## 16. Package Considerations

Likely required packages:

- `lightgbm`
- `xgboost`
- `imbalanced-learn`
- `optuna`
- `shap`
- `pyarrow`
- `statsmodels`

If package installation is needed, install only after checking the current environment. Keep the first baseline runnable with sklearn-only dependencies so the project can progress even if optional packages are unavailable.
