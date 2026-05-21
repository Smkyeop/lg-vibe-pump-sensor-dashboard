# Dashboard-Driven Model Improvement Plan

## Purpose

This plan turns dashboard findings into the next modeling actions. The dashboard is designed to surface three types of evidence:

1. Experiment leaderboard and statistical validation.
2. Important vs low-importance input-variable behavior.
3. Misclassified cases split into near-threshold and large-margin errors.

The model should be improved only when the evidence points to a specific weakness.

## 1. If Baseline Results Are Weak

Symptoms:

- Low event recall.
- Many false negatives during abnormal event windows.
- PR-AUC improves in stratified CV but not in event-aware validation.

Actions:

1. Add `feature_lag`.
2. Add `feature_rolling_basic`.
3. Prioritize LightGBM with `imbalance_weighted`.
4. Tune threshold on event-aware OOF predictions.

Why:

The pump failure signal is likely temporal. Raw sensor values alone may miss drift or sudden changes before abnormal states.

## 2. If False Alarms Are High In August

Symptoms:

- August false alarm rate is high.
- False positives cluster during normal-only periods.
- Large-margin false positives occur far away from abnormal events.

Actions:

1. Review top false-positive timestamps in the dashboard.
2. Compare important sensor distributions in August vs earlier normal periods.
3. Add normal-period drift features or month/elapsed-time features.
4. Calibrate probabilities or raise the operating threshold.
5. Consider a post-processing rule such as requiring consecutive abnormal predictions.

Why:

August contains no abnormal labels, so it is the best available stability test for operational false alarms.

## 3. If Near-Threshold Errors Dominate

Symptoms:

- Most errors have `y_proba` close to the threshold.
- False positives and false negatives are both near the decision boundary.

Actions:

1. Keep the model architecture fixed.
2. Focus on threshold policies:
   - Maximize F1.
   - Maximize recall with minimum precision.
   - Maximize precision with minimum recall.
3. Add probability calibration if needed.
4. Choose the threshold by event-aware OOF results, then verify on August.

Why:

Near-threshold errors usually mean the ranking model is usable, but the operating point is not yet tuned.

Dashboard interpretation:

- If near-threshold errors are mixed between false positives and false negatives, tune the operating threshold before changing the model.
- If near-threshold false positives are mostly in August, raise the threshold or require consecutive abnormal predictions.
- If near-threshold false negatives are mostly inside event windows, choose a recall-oriented threshold and report the increase in false alarms.

## 4. If Large-Margin False Negatives Dominate

Symptoms:

- The model predicts very low abnormal probability during true abnormal windows.
- Important variables do not separate those missed events from normal data.

Actions:

1. Inspect sensor windows around those missed events.
2. Add rolling range, rolling standard deviation, and lag differences.
3. Try longer windows such as 120 or 180 minutes.
4. Train early-warning targets for 30, 60, and 180 minutes.
5. Compare event recall and time-to-detection, not only row-level PR-AUC.

Why:

Large-margin false negatives imply the model does not see the failure pattern with the current features.

Dashboard interpretation:

- If large-margin false negatives occur at event starts, add pre-event rolling and lag-difference features.
- If they occur in the middle of RECOVERING windows, inspect whether the sensor pattern actually returned to normal before the label ended.
- If they are concentrated in one event, consider event-specific operating conditions or local sensor drift.

## 5. If Large-Margin False Positives Dominate

Symptoms:

- The model is highly confident about abnormal state during normal labels.
- False positives occur close to future abnormal events.

Actions:

1. Check whether these are actually early warning signals.
2. Measure distance from false positive timestamp to next abnormal event.
3. If close to future abnormal events, evaluate early-warning labels.
4. If far from events, inspect missingness, outliers, and sensor drift.

Why:

Some apparent false positives may be useful pre-failure warnings rather than true model mistakes.

Dashboard interpretation:

- If a false positive occurs within 180 minutes before the next abnormal event, mark it as an early-warning candidate.
- If a false positive occurs within 24 hours before an event, inspect it as a weak early-warning candidate.
- If a false positive is far from all abnormal events and also appears in August, treat it as normal drift or threshold instability.

Concrete post-processing rules to test:

1. Require 3 consecutive abnormal predictions before alerting.
2. Use a higher threshold for August-like stable normal periods.
3. Suppress isolated one-minute spikes unless rolling probability remains high.
4. Track false alarms per day as a hard constraint, not only PR-AUC.

## 6. Feature Importance Follow-Up

Use the dashboard's feature analysis tab to split variables into important and low-importance groups.

Next actions:

1. Keep high-importance sensors in all candidate models.
2. Check whether high-importance sensors are highly correlated.
3. If several high-importance sensors move together, create aggregate rolling features.
4. If low-importance sensors have high missingness, test dropping them.
5. If missingness differs by label, keep missing indicators.

## 7. Recommended Next Experiment Order

1. Run full baseline lane:

```powershell
& "C:\Users\User\Desktop\lg_vibe_ml\lg_vibe\Scripts\python.exe" -m src.experiment
```

2. Review dashboard Tab 1 and confirm the best baseline under `event_aware`.
3. Run the performance lane:

```powershell
& "C:\Users\User\Desktop\lg_vibe_ml\lg_vibe\Scripts\python.exe" -m src.experiment --scope performance_lane
```

4. Reopen dashboard and inspect:
   - Event recall.
   - August false alarm rate.
   - Near-threshold vs large-margin errors.
   - Important variable distribution differences.
5. Add statistical validation for the best baseline vs best performance-lane candidate.

## 8. Dashboard Trend Checklist

Use this checklist after every experiment run:

1. Experiment Results tab:
   - Did event-aware PR-AUC improve?
   - Did event recall improve?
   - Did August false alarm rate stay acceptable?
   - Is the improvement consistent across folds or driven by one event?
2. Feature Analysis tab:
   - Do top variables show clear NORMAL vs ABNORMAL distribution shifts?
   - Are top variables highly correlated?
   - Are high-missing variables genuinely useful or just noise?
3. Misclassification tab:
   - Are errors near-threshold or large-margin?
   - Are false positives close to upcoming abnormal events?
   - Are false negatives concentrated at event starts, event middles, or event ends?
   - Do suspected label boundary issues repeat across events?

## 9. Model Selection Rule

Prefer the model that satisfies all of the following:

1. Better event-aware event recall than baseline.
2. Lower or acceptable August false alarm rate.
3. Better or similar PR-AUC under event-aware validation.
4. Fewer large-margin false negatives.
5. Statistically defensible improvement when enough experiments are available.

The final choice should not be based on stratified CV alone.
