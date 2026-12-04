"""L6b: Remaining Useful Life with a bootstrap ensemble and uncertainty bands."""
import numpy as np
from .features import kalman_1d

EOL = 20.0   # end-of-life VHI threshold
TRUE_EOL_CYCLE = 282


def simulate_run_to_failure(n=300, seed=1):
    rng = np.random.default_rng(seed)
    c = np.arange(n)
    vhi = 100 - 80 * (c / TRUE_EOL_CYCLE) ** 2.2 + rng.normal(0, 1.5, n)
    return c, kalman_1d(vhi)


def predict_rul(cycles, vhi, t, n_boot=200, horizon=1000, window=120, seed=0):
    """Return (rul_5, rul_50, rul_95) at cycle index t from the VHI history."""
    rng = np.random.default_rng(seed)
    lo = max(0, t - window)
    x, y = cycles[lo:t + 1].astype(float), vhi[lo:t + 1]
    future = np.arange(t, t + horizon, dtype=float)
    ruls = []
    for b in range(n_boot):
        idx = rng.integers(0, x.size, x.size)
        deg = (1, 2, 2, 3)[b % 4]
        coef = np.polyfit(x[idx], y[idx], deg)
        pred = np.polyval(coef, future)
        below = np.where(pred <= EOL)[0]
        ruls.append(below[0] if below.size else horizon)
    r = np.array(ruls)
    return tuple(np.percentile(r, [5, 50, 95]))
