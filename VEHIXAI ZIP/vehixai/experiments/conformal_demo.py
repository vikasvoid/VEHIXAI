"""Run:  python experiments/conformal_demo.py   -> prints results and saves docs/figures/conformal.png"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vehixai.conformal import evaluate

r = evaluate()
print(f"Target safe-rate (lower bound <= true RUL): {r['target']:.0%}")
print(f"Raw bootstrap lower bound : {r['raw_safe_rate']:.1%}")
print(f"Conformal-calibrated bound: {r['cal_safe_rate']:.1%}   (q = {r['q']:.2f})")

fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True, sharey=True)
for ax, key, title, col in [(axs[0], "raw_lo", "Raw bootstrap lower bound", "tab:red"),
                            (axs[1], "cal_lo", "Conformal-calibrated lower bound", "tab:green")]:
    ax.scatter(r["true"], r[key], s=8, c=col, alpha=0.6)
    m = max(r["true"].max(), 1)
    ax.plot([0, m], [0, m], "k--", lw=1)
    ax.set_title(title); ax.set_xlabel("true RUL (cycles)")
axs[0].set_ylabel("predicted lower bound")
fig.suptitle("Points BELOW the dashed line = safe (warns early enough)")
fig.tight_layout()
out = root / "docs" / "figures" / "conformal.png"
fig.savefig(out, dpi=150)
print("Saved", out)
