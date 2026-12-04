"""L5: fault diagnosis (Random Forest) with explainable feature attributions."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from .data import CLASSES
from .features import FEATURE_NAMES


class Diagnoser:
    def __init__(self, seed=0):
        self.rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed)

    def fit(self, F, y):
        self.rf.fit(F, y)
        self.importances = self.rf.feature_importances_
        self.mu = F.mean(0); self.sd = F.std(0) + 1e-9
        return self

    def predict(self, F):
        return self.rf.predict(np.atleast_2d(F))

    def predict_proba(self, F):
        return self.rf.predict_proba(np.atleast_2d(F))

    def explain(self, f, top=3):
        """Lightweight explanation: importance x |z-score| per feature
        (swap in SHAP for the full version)."""
        contrib = self.importances * np.abs((f - self.mu) / self.sd)
        idx = np.argsort(contrib)[::-1][:top]
        return [(FEATURE_NAMES[i], float(contrib[i])) for i in idx]
