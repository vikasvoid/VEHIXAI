import numpy as np
import pytest

from src.vehixai.baselines import (
    fixed_interval_maintenance,
    threshold_alarm,
)


def test_threshold_alarm_flags_windows_when_any_limit_is_exceeded():
    windows = np.array(
        [
            [[0.0, 60.0, 26.0, 10.0], [0.1, 60.5, 26.0, 10.1]],
            [[0.0, 63.0, 26.0, 10.0], [0.0, 63.5, 26.0, 10.0]],
            [[0.0, 60.0, 26.0, 11.0], [0.0, 60.0, 26.0, 11.2]],
        ]
    )

    alarms = threshold_alarm(windows, {"temp": 62.0, "cur": 10.5})

    assert np.array_equal(alarms, [False, True, True])


def test_threshold_alarm_accepts_one_window_and_uses_strict_exceedance():
    window = np.array([[[0.0, 62.0, 26.0, 10.0]]])

    assert threshold_alarm(window, {"temp": 62.0}).tolist() == [False]
    assert threshold_alarm(window, {"temp": 61.9}).tolist() == [True]


@pytest.mark.parametrize(
    "windows, limits",
    [
        (np.zeros((2, 4)), {"temp": 60}),
        (np.zeros((2, 5, 4)), {}),
        (np.zeros((2, 5, 4)), {"unknown": 2}),
        (np.zeros((2, 5, 2)), {"cur": 10}),
        (np.full((2, 5, 4), np.nan), {"temp": 60}),
        (np.zeros((2, 5, 4)), {"temp": np.inf}),
    ],
)
def test_threshold_alarm_rejects_invalid_input(windows, limits):
    with pytest.raises(ValueError):
        threshold_alarm(windows, limits)


def test_fixed_interval_maintenance_counts_waste_and_missed_failures():
    result = fixed_interval_maintenance(
        np.array([50, 100, 150]),
        interval=100,
    )

    assert result == {
        "wasted_life_cycles": 50,
        "missed_failures": 1,
        "assets_evaluated": 3,
    }


@pytest.mark.parametrize(
    "true_rul, interval",
    [
        ([], 10),
        ([[10, 20]], 10),
        ([10, np.nan], 10),
        ([0, 10], 10),
        ([10], 0),
        ([10], 1.5),
        ([10], True),
    ],
)
def test_fixed_interval_maintenance_rejects_invalid_input(true_rul, interval):
    with pytest.raises(ValueError):
        fixed_interval_maintenance(np.asarray(true_rul), interval)
