import numpy as np
from sklearn.model_selection import train_test_split

from src.vehixai.data import make_dataset
from src.vehixai.ensemble import (
    EnsembleDiagnoser,
    compare_accuracy
)
from src.vehixai.features import extract_all


def get_data():
    windows, y = make_dataset(n_healthy=30, n_fault=12, seed=42)
    X = extract_all(windows)

    return train_test_split(
        X, y, test_size=0.2, random_state=42
    )


def test_ensemble_fit_predict():
    X_train, X_test, y_train, y_test = get_data()

    model = EnsembleDiagnoser()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert len(predictions) == len(y_test)


def test_ensemble_probabilities():
    X_train, X_test, y_train, y_test = get_data()

    model = EnsembleDiagnoser()
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)

    assert probabilities.shape == (len(X_test), 4)
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_ensemble_aligns_probabilities_to_rf_class_order():
    X_train, X_test, y_train, _ = get_data()
    model = EnsembleDiagnoser().fit(X_train, y_train)

    original_xgb_probs = model.xgb.predict_proba(X_test)
    original_ensemble_probs = model.predict_proba(X_test)
    original_classes = model.xgb.classes_.copy()

    model.xgb.classes_ = original_classes[::-1]
    model.xgb.predict_proba = lambda F: original_xgb_probs[:, ::-1]

    assert np.allclose(model.predict_proba(X_test), original_ensemble_probs)


def test_compare_accuracy():
    X_train, X_test, y_train, y_test = get_data()

    results = compare_accuracy(
        X_train, y_train, X_test, y_test
    )

    assert set(results.keys()) == {
        "Random Forest",
        "XGBoost",
        "Ensemble"
    }

    for accuracy in results.values():
        assert 0 <= accuracy <= 1