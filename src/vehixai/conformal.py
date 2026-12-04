"""NEW CONTRIBUTION (Vikas R): conformally calibrated, safety-first RUL lower bound.

Problem found in our PoC: the bootstrap-ensemble 90% bands covered the true RUL at
only 2 of 5 checkpoints, and the 5% lower bound sat ABOVE the truth at 3 of 5
(an unsafe, too-late warning).

Fix: split-conformal calibration of the lower bound across many simulated units.
  nonconformity  s = (L_raw - RUL_true) / scale,   scale = (median - L_raw) + 5
  q = finite-sample (1-alpha) quantile of s on calibration units
  L_cal = L_raw - q * scale
Guarantee (exchangeable units): P(RUL_true >= L_cal) >= 1 - alpha.
Maintenance is then triggered on L_cal, not on the mean.
"""
import numpy as np
from .features import kalman_1d
from .rul import predict_rul, EOL

CHECKPOINT_FRACS = (0.35, 0.5, 0.65, 0.8, 0.9)


def simulate_unit(seed):
    """A random run-to-failure unit with its own life length, curvature and noise."""
    rng = np.random.default_rng(seed)
    eol = int(rng.uniform(200, 350))
    p = rng.uniform(1.8, 2.8)
    n = eol + 20
    c = np.arange(n)
    vhi = 100 - 80 * (c / eol) ** p + rng.normal(0, rng.uniform(1.0, 2.5), n)
    return c, kalman_1d(vhi), eol


def raw_records(seeds, n_boot=60):
    """For each unit/checkpoint: (L_raw, median, true_rul)."""
    rows = []
    for s in seeds:
        c, vhi, eol = simulate_unit(s)
        for f in CHECKPOINT_FRACS:
            t = int(f * eol)
            lo, med, _ = predict_rul(c, vhi, t, n_boot=n_boot, seed=s)
            rows.append((lo, med, eol - t))
    return np.array(rows)


def fit_conformal(cal_rows, alpha=0.10):
    lo, med, true = cal_rows.T
    scale = (med - lo) + 5.0
    s = (lo - true) / scale
    n = len(s)
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.sort(s)[k - 1])


def apply_conformal(rows, q):
    lo, med, true = rows.T
    scale = (med - lo) + 5.0
    return lo - q * scale


def evaluate(n_cal=60, n_test=60, alpha=0.10):
    cal = raw_records(range(1000, 1000 + n_cal))
    test = raw_records(range(5000, 5000 + n_test))
    q = fit_conformal(cal, alpha)
    cal_lo = apply_conformal(test, q)
    true = test[:, 2]
    return {
        "q": q,
        "target": 1 - alpha,
        "raw_safe_rate": float(np.mean(test[:, 0] <= true)),   # lower bound not above truth
        "cal_safe_rate": float(np.mean(cal_lo <= true)),
        "raw_lo": test[:, 0], "cal_lo": cal_lo, "true": true,
    }
