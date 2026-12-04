"""L6a: Vehicle Health Index (VHI)."""
import numpy as np

BANDS = [(75, "green"), (50, "amber"), (20, "orange"), (-1, "red")]


def band(vhi):
    for lo, name in BANDS:
        if vhi >= lo:
            return name
    return "red"


class HealthIndex:
    def __init__(self, alpha=0.12):
        self.alpha = alpha

    def fit(self, F_healthy, importances):
        self.mu = F_healthy.mean(0)
        self.sd = F_healthy.std(0) + 1e-9
        w = np.asarray(importances, dtype=float)
        self.w = w / w.sum()
        return self

    def score(self, F):
        z = np.abs((np.atleast_2d(F) - self.mu) / self.sd)
        return 100 * np.exp(-self.alpha * (z @ self.w))


def vehicle_vhi(subsystem_vhi: dict, criticality: dict):
    num = sum(criticality[s] * v for s, v in subsystem_vhi.items())
    return num / sum(criticality[s] for s in subsystem_vhi)
