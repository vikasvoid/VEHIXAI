"""XGBoost diagnosis with local and global SHAP explanations."""

import numpy as np
import xgboost as xgb
import shap

from .features import FEATURE_NAMES


class XGBDiagnoser:
    def __init__(self, feature_names=None, seed=42):
        self._requested_feature_names = feature_names
        self.model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )

    def fit(self, F, y):
        """Train the classifier and record feature and class order."""
        features = np.asarray(F)
        labels = np.asarray(y)
        if features.ndim != 2:
            raise ValueError("F must be a two-dimensional feature matrix")
        if labels.ndim != 1 or len(labels) != len(features):
            raise ValueError("y must be a one-dimensional label per row in F")
        if len(features) == 0:
            raise ValueError("F must contain at least one row")

        self.classes_ = np.unique(labels)
        encoded_labels = np.searchsorted(self.classes_, labels)
        self.model.fit(features, encoded_labels)

        if self._requested_feature_names is not None:
            names = list(self._requested_feature_names)
            if len(names) != features.shape[1]:
                raise ValueError("feature_names must match the number of columns in F")
            self.feature_names_ = names
        elif features.shape[1] == len(FEATURE_NAMES):
            self.feature_names_ = list(FEATURE_NAMES)
        else:
            self.feature_names_ = [
                f"feature_{index}" for index in range(features.shape[1])
            ]
        return self

    def predict(self, F):
        """Return predicted class labels in the original label space."""
        encoded = self.model.predict(np.atleast_2d(F)).astype(int)
        return self.classes_[encoded]

    def predict_proba(self, F):
        """Return probabilities in the original ``classes_`` order."""
        return self.model.predict_proba(np.atleast_2d(F))

    def _shap_values(self, F):
        return shap.TreeExplainer(self.model).shap_values(F)

    def _values_for_class(self, values, row_index, class_index):
        if isinstance(values, list):
            return np.asarray(values[class_index])[row_index].reshape(-1)

        values = np.asarray(values)
        if values.ndim == 3:
            if values.shape[-1] == len(self.classes_):
                return values[row_index, :, class_index]
            if values.shape[0] == len(self.classes_):
                return values[class_index, row_index, :]
            raise ValueError("Unsupported multiclass SHAP output shape")
        if values.ndim == 2:
            contributions = values[row_index].reshape(-1)
            if len(self.classes_) == 2 and class_index == 0:
                contributions = -contributions
            return contributions
        raise ValueError("Unsupported SHAP output shape")

    def explain(self, f, top=3, class_label=None):
        """Return top ``(feature_name, signed_shap_value)`` pairs for one row.

        The predicted class is explained by default. SHAP's binary margin is
        for the positive class, so contributions are sign-reversed for class 0.
        """
        if top < 0:
            raise ValueError("top must be non-negative")
        row = np.asarray(f).reshape(1, -1)
        if row.shape[1] != len(self.feature_names_):
            raise ValueError("f must have the same number of features used for fit")
        if class_label is None:
            class_label = self.predict(row)[0]
        matches = np.flatnonzero(self.classes_ == class_label)
        if not len(matches):
            raise ValueError(f"Unknown class label: {class_label!r}")

        class_index = int(matches[0])
        values = self._shap_values(row)
        contributions = self._values_for_class(values, 0, class_index)
        order = np.argsort(np.abs(contributions))[::-1][:top]
        return [
            (self.feature_names_[index], float(contributions[index]))
            for index in order
        ]

    def feature_importances(self, F):
        """Return global mean-absolute-SHAP importance by feature."""
        features = np.atleast_2d(np.asarray(F))
        if features.shape[1] != len(self.feature_names_):
            raise ValueError("F must have the same features used to fit the model")
        values = self._shap_values(features)
        if isinstance(values, list):
            scores = np.mean(
                np.abs(np.stack([np.asarray(value) for value in values])),
                axis=(0, 1),
            )
        else:
            values = np.asarray(values)
            if values.ndim == 3:
                if (
                    values.shape[0] == len(self.classes_)
                    and values.shape[-1] == len(self.feature_names_)
                ):
                    scores = np.mean(np.abs(values), axis=(0, 1))
                elif values.shape[1] == len(self.feature_names_):
                    scores = np.mean(np.abs(values), axis=(0, 2))
                else:
                    raise ValueError("Unsupported multiclass SHAP output shape")
            elif values.ndim == 2:
                scores = np.mean(np.abs(values), axis=0)
            else:
                raise ValueError("Unsupported SHAP output shape")
        order = np.argsort(scores)[::-1]
        return [
            (self.feature_names_[index], float(scores[index]))
            for index in order
        ]


def soft_vote(prob_list, weights=None):
    """Average aligned class-probability matrices with normalized weights."""
    if len(prob_list) == 0:
        raise ValueError("prob_list must contain at least one matrix")
    probabilities = np.stack([np.asarray(p, dtype=float) for p in prob_list])
    if probabilities.ndim != 3:
        raise ValueError("prob_list must contain 2D probability matrices")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("probabilities must be finite")
    if not np.allclose(probabilities.sum(axis=2), 1.0, atol=1e-6):
        raise ValueError("each probability row must sum to 1")

    if weights is None:
        normalized_weights = np.ones(probabilities.shape[0], dtype=float)
    else:
        normalized_weights = np.asarray(weights, dtype=float)
        if normalized_weights.shape != (probabilities.shape[0],):
            raise ValueError("weights must contain one value per probability matrix")
        if not np.all(np.isfinite(normalized_weights)) or np.any(normalized_weights < 0):
            raise ValueError("weights must be finite and non-negative")
    total_weight = normalized_weights.sum()
    if total_weight <= 0:
        raise ValueError("weights must have a positive sum")
    normalized_weights /= total_weight
    return np.tensordot(normalized_weights, probabilities, axes=1)