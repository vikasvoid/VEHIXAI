"""VEHIXAI web experience.   Run:  python web/server.py   then open http://localhost:5000

A thin Flask layer over the same VEHIXAI model the Streamlit dashboard uses.
The model code in src/vehixai is untouched; this file only exposes it as JSON
for the scroll-driven 3D front end in web/static/.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from vehixai.pipeline import Vehixai
from vehixai.data import make_window, CLASSES, CHANNELS
from vehixai.rul import simulate_run_to_failure, predict_rul, TRUE_EOL_CYCLE, EOL
from vehixai.decision import risk, decide, ACTIONS

STATIC = pathlib.Path(__file__).resolve().parent / "static"
app = Flask(__name__, static_folder=str(STATIC), static_url_path="")

print("Training VEHIXAI on synthetic data ...", flush=True)
_t0 = time.time()
MODEL = Vehixai().train()
METRICS = MODEL.evaluate()
CYC, VHI = simulate_run_to_failure()
RUL_FROM, RUL_TO = 60, 270
RUL_BANDS = {t: predict_rul(CYC, VHI, t) for t in range(RUL_FROM, RUL_TO + 1)}
print(f"Ready in {time.time() - _t0:.1f}s", flush=True)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/api/meta")
def meta():
    return jsonify({
        "classes": CLASSES,
        "channels": CHANNELS,
        "actions": ACTIONS,
        "metrics": {
            "false_alarm_rate": METRICS["false_alarm_rate"],
            "anomaly_recall": METRICS["anomaly_recall"],
            "diag_accuracy": METRICS["diag_accuracy"],
            "diag_macro_f1": METRICS["diag_macro_f1"],
            "confusion": METRICS["confusion"].tolist(),
        },
        "rul": {"from": RUL_FROM, "to": RUL_TO, "eol": EOL, "true_eol_cycle": TRUE_EOL_CYCLE},
    })


@app.get("/api/infer")
def infer():
    state = _clamp(request.args.get("state", 0, type=int), 0, 3)
    sev = _clamp(request.args.get("severity", 0.7, type=float), 0.15, 1.0)
    seed = _clamp(request.args.get("seed", 1, type=int), 0, 9999)
    fmea = _clamp(request.args.get("fmea", 8, type=int), 1, 10)
    cyc = _clamp(request.args.get("cycle", 180, type=int), RUL_FROM, RUL_TO)

    w = make_window(state, sev if state else 0.0, np.random.default_rng(seed))
    out = MODEL.infer(w)
    lo, med, hi = RUL_BANDS[cyc]
    r = risk(0.8 if out["alarm"] else 0.05, fmea, 0.3)
    action = decide(r, lo if out["alarm"] else None)
    return jsonify({
        "state": state, "severity": sev, "seed": seed,
        "window": np.round(w, 4).T.tolist(),          # [channel][sample]
        "vhi": out["vhi"], "band": out["band"], "alarm": out["alarm"],
        "fault": out["fault"], "confidence": out["confidence"],
        "anomaly_score": out["anomaly_score"], "threshold": out["threshold"],
        "explanation": [[n, v] for n, v in out["explanation"]],
        "risk": float(r), "action": action,
    })


@app.get("/api/rul")
def rul():
    return jsonify({
        "cycles": CYC.tolist(),
        "vhi": np.round(VHI, 3).tolist(),
        "eol": EOL,
        "true_eol_cycle": TRUE_EOL_CYCLE,
        "bands": {str(t): [float(x) for x in b] for t, b in RUL_BANDS.items()},
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
