"""
OWNER: Shetty Rithesh Santhosh
Branch: feature/xgboost-shap
TASK: Add XGBoost + SHAP to the diagnosis layer (L5).
"""
import numpy as np
import xgboost as xgb
import shap
class XGBDiagnoser:
    def __init__(self):
        self.model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=42
        )
    def fit(self, F, y):
        """Train the XGBoost classifier."""
        self.model.fit(F, y)
        return self
    def predict_proba(self, F):
        """Return class probabilities."""
        return self.model.predict_proba(F)
    def explain(self, f, top=3):
        """Return top features using SHAP values."""
        explainer = shap.TreeExplainer(self.model)
        values = explainer.shap_values(
            np.asarray(f).reshape(1, -1)
        )
        if isinstance(values, list):
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[0, :, -1]
        else:
            values = values.reshape(-1)
        importance = np.abs(values)
        indices = np.argsort(importance)[::-1][:top]
        return indices.tolist()
def soft_vote(prob_list, weights=None):
    """Average class probabilities from several models (Eq. 13)."""
    P = np.asarray(prob_list)
    w = (
        np.ones(len(P)) / len(P)
        if weights is None
        else np.asarray(weights, dtype=float)
    )
    w = w / w.sum()
    return np.tensordot(w, P, axes=1)