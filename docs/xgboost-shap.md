# XGBoost diagnosis and SHAP explanations

The VEHIXAI XGBoost diagnoser learns fault classes from the same 15 sensor
features used by the rest of the diagnosis layer. XGBoost builds a sequence of
small decision trees; each new tree focuses on examples the previous trees
handled poorly. The result is a class prediction and one probability per class.

SHAP explains the trained model's output by attributing part of the prediction
to each input feature. `XGBDiagnoser.explain(feature_row)` returns the strongest
signed feature contributions for the predicted class, with domain feature
names such as `vib_rms` and `temp_mean`. Pass `class_label=` to explain another
class. `feature_importances(feature_matrix)` summarizes mean absolute SHAP
contribution across rows (and classes for multiclass models); larger values
indicate more influence, not whether a feature is harmful or causal.

For the current repository, integration checks use `make_dataset` in
`src/vehixai/data.py`, which generates synthetic vibration, temperature,
voltage, and current signals for healthy and three fault states. These checks
demonstrate the end-to-end feature/training/prediction/explanation wiring, but
they are not evidence of performance on real vehicle telemetry. Real-world
validation requires an approved, representative vehicle dataset.
