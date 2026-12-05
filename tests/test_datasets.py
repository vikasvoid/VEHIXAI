import numpy as np
import pandas as pd
import pytest

from src.vehixai.data import (
    make_feature_dataset,
    make_sample_dataset,
    load_feature_csv,
)
from src.vehixai.datasets import (
    BATTERY_FEATURES,
    CMAPSS_COLUMNS,
    load_battery,
    load_cmapss,
    make_battery_windows,
    make_windows,
    split_by_unit,
)
from src.vehixai.features import FEATURE_NAMES


def _cmapss_row(unit, cycle, sensor=1.0):
    return [unit, cycle, 0.1, 0.2, 0.3] + [sensor] * 21


def _battery_row(cell, cycle, capacity):
    return {
        "cell": cell,
        "cycle": cycle,
        "discharge_ah": capacity,
        "charge_ah": capacity + 0.1,
        "coulombic_efficiency": 0.98,
        "v_max": 4.2,
        "v_min": 2.6,
        "duration_s": 100.0,
    }


def test_load_cmapss_removes_incomplete_and_exact_duplicate_rows(tmp_path):
    rows = [
        _cmapss_row(1, 1),
        _cmapss_row(1, 1),
        _cmapss_row(1, 2, 2.0),
        _cmapss_row(2, 1),
    ]
    rows[-1][-1] = np.nan
    path = tmp_path / "train_FD001.txt"
    pd.DataFrame(rows).to_csv(path, sep=" ", header=False, index=False)

    records = load_cmapss(path)

    assert records.columns.tolist() == [*CMAPSS_COLUMNS, "RUL"]
    assert records[["unit", "cycle", "RUL"]].values.tolist() == [
        ["1", 1.0, 1.0],
        ["1", 2.0, 0.0],
    ]
    windows, labels = make_windows(records, n=2)
    assert windows.shape == (1, 2, 21)
    assert labels.tolist() == [0.0]


def test_load_cmapss_rejects_ambiguous_cycles_and_invalid_width(tmp_path):
    ambiguous = tmp_path / "ambiguous.txt"
    pd.DataFrame(
        [_cmapss_row(1, 1), _cmapss_row(1, 1, 2.0)]
    ).to_csv(ambiguous, sep=" ", header=False, index=False)
    with pytest.raises(ValueError, match="conflicting records"):
        load_cmapss(ambiguous)

    malformed = tmp_path / "malformed.txt"
    pd.DataFrame([[1, 1, 2]]).to_csv(malformed, sep=" ", header=False, index=False)
    with pytest.raises(ValueError, match="Expected 26"):
        load_cmapss(malformed)


def test_battery_loader_preserves_string_ids_and_predicts_next_capacity(tmp_path):
    rows = [
        _battery_row("B0005", 1, 1.8),
        _battery_row("B0005", 2, 1.7),
        _battery_row("B0005", 3, 1.6),
        _battery_row("B0006", 1, 1.9),
    ]
    rows.append(dict(rows[0]))
    rows[-1]["charge_ah"] = np.nan
    path = tmp_path / "cycles.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    records = load_battery(path)
    windows, labels = make_battery_windows(records, n=2)

    assert records["unit"].tolist() == ["B0005", "B0005", "B0005", "B0006"]
    assert windows.shape == (1, 2, len(BATTERY_FEATURES))
    assert labels.tolist() == [1.6]


def test_battery_loader_rejects_conflicting_cell_cycles(tmp_path):
    path = tmp_path / "cycles.csv"
    pd.DataFrame(
        [_battery_row("B0005", 1, 1.8), _battery_row("B0005", 1, 1.7)]
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="conflicting records"):
        load_battery(path)


def test_split_by_unit_is_reproducible_and_disjoint():
    frame = pd.DataFrame(
        {"unit": np.repeat(["A", "B", "C", "D", "E"], 3), "cycle": [1, 2, 3] * 5}
    )

    train, test = split_by_unit(frame, test_frac=0.4, seed=7)
    train_again, test_again = split_by_unit(frame, test_frac=0.4, seed=7)

    assert set(train["unit"]).isdisjoint(test["unit"])
    assert train["unit"].tolist() == train_again["unit"].tolist()
    assert test["unit"].tolist() == test_again["unit"].tolist()
    with pytest.raises(ValueError, match="At least two units"):
        split_by_unit(frame[frame["unit"] == "A"])
    with pytest.raises(ValueError, match="test_frac"):
        split_by_unit(frame, test_frac=1)


def test_windows_do_not_cross_cycle_gaps_or_assets():
    records = pd.DataFrame(
        {
            "unit": ["A", "A", "A", "B", "B", "B"],
            "cycle": [1, 2, 4, 1, 2, 3],
            "sensor_1": np.arange(6, dtype=float),
            "RUL": [3, 2, 0, 2, 1, 0],
        }
    )

    windows, labels = make_windows(records, n=2)

    assert windows.shape == (3, 2, 1)
    assert labels.tolist() == [2.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="positive integer"):
        make_windows(records, n=0)


def test_sample_and_feature_loader_have_canonical_model_schema(tmp_path):
    windows, labels = make_sample_dataset(seed=42)
    same_windows, same_labels = make_sample_dataset(seed=42)
    features, targets = make_feature_dataset(windows, labels)
    assert np.array_equal(windows, same_windows)
    assert np.array_equal(labels, same_labels)
    assert features.columns.tolist() == FEATURE_NAMES
    assert targets.tolist() == labels.tolist()

    reordered = features.loc[:, list(reversed(FEATURE_NAMES))].copy()
    reordered["target"] = labels
    reordered = pd.concat([reordered, reordered.iloc[[0]]], ignore_index=True)
    reordered.iloc[-1, 0] = np.nan
    path = tmp_path / "features.csv"
    reordered.to_csv(path, index=False)

    loaded, loaded_targets = load_feature_csv(path)

    assert loaded.columns.tolist() == FEATURE_NAMES
    assert len(loaded) == len(features)
    assert loaded_targets.tolist() == labels.tolist()
    with pytest.raises(ValueError, match="missing required"):
        load_feature_csv(path, target_column="missing_target")
