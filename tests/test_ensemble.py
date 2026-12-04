import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from src.vehixai.ensemble import (
    EnsembleDiagnoser,
    compare_accuracy
)


def get_data():
    X, y = make_classification(
        n_samples=200,
        n_features=5,
        n_informative=3,
        n_redundant=0,
        random_state=42
    )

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

    assert probabilities.shape == (len(X_test), 2)
    assert np.allclose(probabilities.sum(axis=1), 1)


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