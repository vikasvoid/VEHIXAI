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
    """Return True per window if any channel mean exceeds its limit.
    limits example: {"temp": 70, "cur": 11.5}   (channel order: vib, temp, volt, cur)"""
    raise NotImplementedError("TODO")


def fixed_interval_maintenance(true_rul: np.ndarray, interval: int) -> dict:
    """Return wasted life (cycles thrown away) and number of missed failures."""
    raise NotImplementedError("TODO")
