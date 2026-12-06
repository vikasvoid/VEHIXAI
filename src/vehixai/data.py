"""Synthetic demo signals and shared tabular diagnosis-data helpers."""
from pathlib import Path

import numpy as np
import pandas as pd

FS = 200          # Hz
DUR = 2.0         # seconds per window
CLASSES = ["healthy", "bearing_wear", "overheating", "electrical_fault"]
CHANNELS = ["vib", "temp", "volt", "cur"]


def make_window(state: int, severity: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(FS * DUR)) / FS
    n = t.size
    vib = 0.5 * np.sin(2 * np.pi * 25 * t) + 0.1 * rng.standard_normal(n)
    temp = 60 + 0.5 * rng.standard_normal(n)
    volt = 26 + 0.1 * rng.standard_normal(n)
    cur = 10 + 0.2 * rng.standard_normal(n)
    if state == 1:    # bearing wear: extra energy at 72 and 95 Hz
        vib += severity * (0.12 * np.sin(2 * np.pi * 72 * t) + 0.09 * np.sin(2 * np.pi * 95 * t))
    elif state == 2:  # overheating: temperature and current rise
        temp += severity * 3 + 0.5 * t
        cur += severity * 0.4
    elif state == 3:  # electrical fault: voltage sag + ripple, higher current
        volt += -severity * 0.5 + severity * 0.15 * np.sin(2 * np.pi * 50 * t)
        cur += severity * 0.8
    return np.stack([vib, temp, volt, cur], axis=1)


def make_dataset(n_healthy=900, n_fault=300, seed=42):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n_healthy):
        X.append(make_window(0, 0.0, rng)); y.append(0)
    for c in (1, 2, 3):
        for _ in range(n_fault):
            X.append(make_window(c, rng.uniform(0.15, 1.0), rng)); y.append(c)
    return np.array(X), np.array(y)


def make_sample_dataset(seed=42):
    """Return a small, reproducible set of raw windows for demos and tests."""
    return make_dataset(n_healthy=4, n_fault=2, seed=seed)


def make_feature_dataset(windows, labels):
    """Extract the canonical named features shared by diagnosis estimators."""
    from .features import FEATURE_NAMES, extract_all

    values = np.asarray(windows)
    target = np.asarray(labels)
    if values.ndim != 3 or values.shape[0] == 0:
        raise ValueError("windows must be a non-empty three-dimensional array")
    if target.ndim != 1 or len(target) != len(values):
        raise ValueError("labels must contain one target per window")

    features = extract_all(values)
    return (
        pd.DataFrame(features, columns=FEATURE_NAMES),
        pd.Series(target, name="target"),
    )


def load_feature_csv(
    path: str | Path, target_column: str = "target"
) -> tuple[pd.DataFrame, pd.Series]:
    """Load canonical model features, dropping incomplete/exact duplicate rows.

    The returned DataFrame always uses ``features.FEATURE_NAMES`` ordering,
    which keeps Random Forest and XGBoost inputs structurally identical.
    """
    from .features import FEATURE_NAMES

    if target_column in FEATURE_NAMES:
        raise ValueError("target_column must not be a feature name")
    frame = pd.read_csv(path)
    required = [*FEATURE_NAMES, target_column]
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"Feature dataset is missing required columns: {sorted(missing)}")

    frame = frame.loc[:, required].drop_duplicates().copy()
    for column in FEATURE_NAMES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame.loc[:, FEATURE_NAMES] = frame.loc[:, FEATURE_NAMES].replace(
        [np.inf, -np.inf], np.nan
    )
    frame = frame.dropna(subset=required).reset_index(drop=True)
    if frame.empty:
        raise ValueError("Feature dataset contains no complete records")
    return frame.loc[:, FEATURE_NAMES], frame[target_column].rename("target")
