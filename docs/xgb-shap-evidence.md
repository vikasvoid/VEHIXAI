# XGBoost + SHAP integration evidence

Prepared for Shetty Rithesh Santhosh's VEHIXAI L5 diagnosis contribution.
The commit and merged pull request are authored under the GitHub account
`shetty-4314r`; see the commit history for attribution. This evidence does not
include a Copilot co-author trailer.

## Reproduce the evidence

From the repository root, run:

```powershell
python experiments/xgb_shap_evidence.py
python -m pytest -q
```

The script writes `docs/figures/xgb-shap-evidence.png`. It builds sensor
windows with VEHIXAI's `make_dataset`, extracts the project's 15 features,
trains XGBoost on a stratified training split, predicts the held-out split,
and produces local and global SHAP values. A fixed seed makes the run
reproducible.

![XGBoost prediction, SHAP and ensemble evidence](figures/xgb-shap-evidence.png)

## What the evidence demonstrates

- **Dataset and predictions:** VEHIXAI's current `make_dataset` is a synthetic
  multi-sensor generator, not recorded vehicle telemetry. It defines four
  classes: healthy, bearing wear, overheating, and electrical fault. The
  demonstration uses 232 training rows and 78 held-out rows. On this fixed
  synthetic split, XGBoost accuracy was 96.2%; this is not a real-world
  performance estimate.
- **Local and global SHAP:** the figure shows signed feature contributions
  for one held-out prediction and mean absolute SHAP rankings over held-out
  examples. SHAP measures contribution to the model output; it does not prove
  causality.
- **Binary and multiclass:** the actual project target is multiclass. The
  `test_multiclass_shap_returns_named_local_and_global_importance` test checks
  four-class output. The
  `test_binary_shap_handles_nonzero_labels` test also exercises binary output
  using a healthy-versus-overheating subset of the generated signals and
  non-contiguous source labels, checking label mapping, probability shape, and
  named explanations.
- **Ensemble alignment and soft voting:** `test_ensemble_aligns_probabilities_to_rf_class_order`
  reverses the XGBoost class and probability-column order and checks that the
  ensemble result remains unchanged. `test_ensemble_probabilities` checks the
  four-class output and normalized rows. `test_soft_vote_normalizes_weights_and_rejects_invalid_inputs`
  checks weighted soft voting and invalid probability/weight handling.

## Test results

The full repository suite passed:

```text
python -m pytest -q
11 passed
```
