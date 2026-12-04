"""L2 (Kalman denoising) and L3 (FFT / Haar wavelet / statistical features)."""
import numpy as np
from .data import FS

FEATURE_NAMES = [
    "vib_rms", "vib_kurtosis", "vib_crest", "band60_110", "band20_30", "spec_entropy",
    "dwt_d1", "dwt_d2", "dwt_d3",
    "temp_mean", "temp_trend", "volt_mean", "volt_std", "cur_mean", "cur_std",
]


def kalman_1d(z, q_ratio=0.5, r_ratio=0.2):
    """Scalar Kalman filter (random-walk state model)."""
    var = np.var(z) + 1e-12
    Q, R = q_ratio * var, r_ratio * var
    x, P = z[0], var
    out = np.empty_like(z, dtype=float)
    for k, zk in enumerate(z):
        P = P + Q
        K = P / (P + R)
        x = x + K * (zk - x)
        P = (1 - K) * P
        out[k] = x
    return out


def haar_detail_energies(x, levels=3):
    a = np.asarray(x, dtype=float)
    energies = []
    for _ in range(levels):
        if a.size % 2:
            a = a[:-1]
        d = (a[0::2] - a[1::2]) / np.sqrt(2)
        a = (a[0::2] + a[1::2]) / np.sqrt(2)
        energies.append(np.sum(d ** 2))
    total = sum(energies) + 1e-12
    return [e / total for e in energies]


def extract(window):
    """window: (n_samples, 4) -> feature vector of length 15."""
    w = np.stack([kalman_1d(window[:, i]) for i in range(window.shape[1])], axis=1)
    vib, temp, volt, cur = w.T
    rms = np.sqrt(np.mean(vib ** 2))
    kurt = np.mean((vib - vib.mean()) ** 4) / (np.var(vib) ** 2 + 1e-12)
    crest = np.max(np.abs(vib)) / (rms + 1e-12)
    spec = np.abs(np.fft.rfft(vib)) ** 2
    freqs = np.fft.rfftfreq(vib.size, 1 / FS)
    tot = spec.sum() + 1e-12
    p = spec / tot
    ent = -np.sum(p * np.log(p + 1e-12))
    b1 = spec[(freqs >= 60) & (freqs <= 110)].sum() / tot
    b2 = spec[(freqs >= 20) & (freqs <= 30)].sum() / tot
    d1, d2, d3 = haar_detail_energies(vib)
    t = np.arange(temp.size) / FS
    slope = np.polyfit(t, temp, 1)[0]
    return np.array([rms, kurt, crest, b1, b2, ent, d1, d2, d3,
                     temp.mean(), slope, volt.mean(), volt.std(), cur.mean(), cur.std()])


def extract_all(windows):
    return np.array([extract(w) for w in windows])
