"""L1: synthetic multi-sensor data (vibration, temperature, voltage, current)."""
import numpy as np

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
