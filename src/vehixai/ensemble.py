import numpy as np
from sklearn.metrics import accuracy_score

from .diagnose import Diagnoser
from .xgb_diagnoser import XGBDiagnoser, soft_vote


class EnsembleDiagnoser:
    """Combine Random Forest and XGBoost using soft voting."""

    def __init__(self, rf_weight=0.5, xgb_weight=0.5, seed=42):
        self.rf = Diagnoser(seed=seed)
        self.xgb = XGBDiagnoser()

        self.weights = [rf_weight, xgb_weight]

    def fit(self, F, y):
        """Train both models."""
        self.rf.fit(F, y)
        self.xgb.fit(F, y)
        self.classes_ = self.rf.rf.classes_
        return self

    def predict_proba(self, F):
        """Combine probabilities from both models."""
        rf_probs = self.rf.predict_proba(F)
        xgb_probs = self.xgb.predict_proba(F)

        # Map by original labels; XGBoost internally trains on encoded labels.
        xgb_classes = self.xgb.classes_
        aligned_xgb = np.zeros_like(rf_probs)

        for i, class_label in enumerate(xgb_classes):
            positions = np.flatnonzero(self.classes_ == class_label)
            if not len(positions):
                raise ValueError(
                    f"XGBoost class {class_label!r} is missing from Random Forest classes"
                )
            position = int(positions[0])
            aligned_xgb[:, position] = xgb_probs[:, i]

        return soft_vote(
            [rf_probs, aligned_xgb],
            weights=self.weights
        )

    def predict(self, F):
        """Return the final predicted class."""
        probabilities = self.predict_proba(F)
        return self.classes_[np.argmax(probabilities, axis=1)]


def compare_accuracy(F_train, y_train, F_test, y_test):
    """Compare Random Forest, XGBoost and their ensemble."""

    rf = Diagnoser().fit(F_train, y_train)
    xgb_model = XGBDiagnoser().fit(F_train, y_train)
    ensemble = EnsembleDiagnoser().fit(F_train, y_train)

    results = {
        "Random Forest": accuracy_score(y_test, rf.predict(F_test)),
        "XGBoost": accuracy_score(
            y_test,
            xgb_model.predict(F_test)
        ),
        "Ensemble": accuracy_score(
            y_test,
            ensemble.predict(F_test)
        )
    }

    return results