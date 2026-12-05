"""OWNER: Shashidhar  |  Branch: feature/baselines-evaluation
TASK: Baselines + evaluation + plots (Section 7.3 of the paper) and the test suite.

TODO (tick each when done):
[ ] 1. threshold_alarm(): fixed limit per sensor (the OBD/ECU baseline)
[ ] 2. fixed_interval_maintenance(): replace every N cycles; count wasted healthy life
[ ] 3. In evaluate.py compare VEHIXAI vs baselines: false-alarm rate, recall, accuracy
[ ] 4. Save plots (confusion matrix, score histogram, RUL band) to docs/figures/
[ ] 5. Add tests in tests/ for every new function; keep `pytest -q` green
"""
import numpy as np


def threshold_alarm(windows: np.ndarray, limits: dict) -> np.ndarray:
    """Alarm when any selected channel's window mean exceeds its limit.

    ``windows`` has shape ``(n_windows, n_samples, n_channels)`` and uses
    VEHIXAI's channel order: vibration, temperature, voltage, current.
    """
    values = np.asarray(windows, dtype=float)
    if values.ndim != 3 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("windows must have shape (n_windows, n_samples, n_channels)")
    if not np.all(np.isfinite(values)):
        raise ValueError("windows must contain only finite values")
    if not isinstance(limits, dict) or not limits:
        raise ValueError("limits must be a non-empty channel-to-limit mapping")

    channel_indices = {"vib": 0, "temp": 1, "volt": 2, "cur": 3}
    alarms = np.zeros(values.shape[0], dtype=bool)
    for channel, limit in limits.items():
        if channel not in channel_indices:
            raise ValueError(f"Unknown sensor channel: {channel!r}")
        if channel_indices[channel] >= values.shape[2]:
            raise ValueError(f"windows do not contain channel {channel!r}")
        if not np.isscalar(limit) or not np.isfinite(limit):
            raise ValueError(f"limit for {channel!r} must be a finite number")
        channel_means = values[:, :, channel_indices[channel]].mean(axis=1)
        alarms |= channel_means > float(limit)
    return alarms


def fixed_interval_maintenance(true_rul: np.ndarray, interval: int) -> dict:
    """Evaluate one fixed-time replacement per independent asset life.

    Each ``true_rul`` value is the asset's true useful-life duration in cycles.
    Replacing at ``interval`` wastes ``life - interval`` healthy cycles when
    life exceeds the interval. A life shorter than the interval is counted as
    a missed failure before scheduled replacement.
    """
    lives = np.asarray(true_rul, dtype=float)
    if lives.ndim != 1 or lives.size == 0:
        raise ValueError("true_rul must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(lives)) or np.any(lives <= 0):
        raise ValueError("true_rul values must be finite and positive")
    if isinstance(interval, (bool, np.bool_)) or not isinstance(
        interval, (int, np.integer)
    ) or interval <= 0:
        raise ValueError("interval must be a positive integer number of cycles")

    wasted = np.maximum(lives - interval, 0)
    return {
        "wasted_life_cycles": int(wasted.sum()),
        "missed_failures": int(np.count_nonzero(lives < interval)),
        "assets_evaluated": int(lives.size),
    }
