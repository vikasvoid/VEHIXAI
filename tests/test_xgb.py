import numpy as np
import pytest

from src.vehixai.data import make_dataset
from src.vehixai.features import FEATURE_NAMES, extract_all
from src.vehixai.xgb_diagnoser import XGBDiagnoser, soft_vote


@pytest.fixture(scope="module")
def vehicle_features():
    """Use a small reproducible sample from VEHIXAI's own sensor generator."""
    windows, labels = make_dataset(n_healthy=30, n_fault=12, seed=17)
    return extract_all(windows), labels


def test_xgb_fit_predict_on_vehicle_features(vehicle_features):
    features, labels = vehicle_features
    model = XGBDiagnoser().fit(features, labels)

    probabilities = model.predict_proba(features)
    predictions = model.predict(features)

    assert probabilities.shape == (len(features), 4)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert set(predictions).issubset(set(labels))
    assert np.mean(predictions == labels) > 0.75
    assert np.array_equal(model.classes_, np.array([0, 1, 2, 3]))


def test_multiclass_shap_returns_named_local_and_global_importance(vehicle_features):
    features, labels = vehicle_features
    model = XGBDiagnoser().fit(features, labels)
    explanation = model.explain(features[0], top=4)
    global_importance = model.feature_importances(features)

    assert len(explanation) == 4
    assert all(name in FEATURE_NAMES for name, _ in explanation)
    assert all(np.isfinite(value) for _, value in explanation)
    assert any(value != 0 for _, value in explanation)
    assert len(global_importance) == len(FEATURE_NAMES)
    assert all(name in FEATURE_NAMES for name, _ in global_importance)
    assert all(score >= 0 and np.isfinite(score) for _, score in global_importance)
    assert global_importance[0][1] > 0
    assert global_importance == sorted(
        global_importance, key=lambda item: item[1], reverse=True
    )


def test_binary_shap_handles_nonzero_labels(vehicle_features):
    features, labels = vehicle_features
    selected = np.isin(labels, [0, 2])
    binary_features = features[selected]
    binary_labels = np.where(labels[selected] == 0, 2, 7)
    model = XGBDiagnoser().fit(binary_features, binary_labels)

    probabilities = model.predict_proba(binary_features[:4])
    explanation = model.explain(
        binary_features[0],
        top=3,
        class_label=model.classes_[0],
    )

    assert np.array_equal(model.classes_, [2, 7])
    assert probabilities.shape == (4, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert len(explanation) == 3
    assert all(name in FEATURE_NAMES for name, _ in explanation)
    assert any(value != 0 for _, value in explanation)


def test_soft_vote_normalizes_weights_and_rejects_invalid_inputs():
    p1 = np.array([[0.8, 0.2]])
    p2 = np.array([[0.4, 0.6]])
    assert np.allclose(soft_vote([p1, p2], weights=[3, 1]), [[0.7, 0.3]])

    with pytest.raises(ValueError, match="positive sum"):
        soft_vote([p1, p2], weights=[0, 0])
    with pytest.raises(ValueError, match="sum to 1"):
        soft_vote([np.array([[0.8, 0.3]])])
