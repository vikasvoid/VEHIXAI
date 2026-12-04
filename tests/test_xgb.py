import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from src.vehixai.xgb_diagnoser import XGBDiagnoser, soft_vote


def test_xgb_fit_predict():
    X, y = make_classification(
        n_samples=100,
        n_features=5,
        random_state=42
    )

    model = XGBDiagnoser()
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (100, 2)
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_xgb_explain():
    X, y = make_classification(
        n_samples=100,
        n_features=5,
        random_state=42
    )

    model = XGBDiagnoser()
    model.fit(X, y)

    features = model.explain(X[0], top=3)

    assert len(features) == 3


def test_soft_vote():
    p1 = np.array([[0.8, 0.2]])
    p2 = np.array([[0.4, 0.6]])

    result = soft_vote([p1, p2])

    assert np.allclose(result, [[0.6, 0.4]])