"""OWNER: Shetty Rithesh Santhosh  |  Branch: feature/xgboost-shap
TASK: Add XGBoost + SHAP to the diagnosis layer (L5).

TODO (tick each when done):
[ ] 1. pip install xgboost shap, then add both to requirements.txt
[ ] 2. Implement XGBDiagnoser.fit / predict_proba (same interface as diagnose.Diagnoser)
[ ] 3. Implement explain() using shap.TreeExplainer -> top features per prediction
[ ] 4. Implement soft-voting ensemble (RF + XGB), see Eq. 13 in the paper
[ ] 5. Add tests in tests/test_xgb.py and compare accuracy vs the Random Forest
"""
import numpy as np


class XGBDiagnoser:
    def fit(self, F, y):
        raise NotImplementedError("TODO: train xgboost.XGBClassifier")

    def predict_proba(self, F):
        raise NotImplementedError

    def explain(self, f, top=3):
        raise NotImplementedError("TODO: SHAP values for one sample")


def soft_vote(prob_list, weights=None):
    """Average class probabilities from several models (Eq. 13)."""
    P = np.array(prob_list)
    w = np.ones(len(P)) / len(P) if weights is None else np.asarray(weights)
    return np.tensordot(w, P, axes=1)
