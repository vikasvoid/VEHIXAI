"""Run the full VEHIXAI proof-of-concept in the terminal:  python run_demo.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import numpy as np
from vehixai.pipeline import Vehixai
from vehixai.rul import simulate_run_to_failure, predict_rul, TRUE_EOL_CYCLE
from vehixai.decision import risk, decide
from vehixai.data import make_window

print("Training VEHIXAI on synthetic data...")
m = Vehixai().train()
r = m.evaluate()
print(f"\n[L4] False-alarm rate : {r['false_alarm_rate']:.1%}")
print(f"[L4] Anomaly recall   : {r['anomaly_recall']:.1%}")
print(f"[L5] Diagnosis acc    : {r['diag_accuracy']:.1%}   macro-F1: {r['diag_macro_f1']:.3f}")
print("Confusion matrix:\n", r["confusion"])

print("\n[L6] RUL on a simulated run-to-failure trajectory")
c, vhi = simulate_run_to_failure()
print(f"{'cycle':>6} {'trueRUL':>8} {'5%':>6} {'median':>7} {'95%':>6}")
for t in (100, 140, 180, 220, 250):
    lo, med, hi = predict_rul(c, vhi, t)
    print(f"{t:>6} {TRUE_EOL_CYCLE - t:>8} {lo:>6.0f} {med:>7.0f} {hi:>6.0f}")

print("\n[L7] Live inference examples")
rng = np.random.default_rng(7)
for state, sev in [(0, 0), (1, 0.8), (2, 0.9), (3, 0.7)]:
    out = m.infer(make_window(state, sev, rng))
    lo, med, _ = predict_rul(c, vhi, 220)
    rk = risk(0.8 if out["alarm"] else 0.05, severity=8, detectability=0.3)
    print(f"{out['fault']:<17} VHI={out['vhi']:5.1f} ({out['band']:<6}) "
          f"conf={out['confidence']:.2f} -> {decide(rk, lo if out['alarm'] else None)}")
