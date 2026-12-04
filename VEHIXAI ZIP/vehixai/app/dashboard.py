"""Streamlit dashboard:  streamlit run app/dashboard.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from vehixai.pipeline import Vehixai
from vehixai.data import make_window, CLASSES, CHANNELS
from vehixai.rul import simulate_run_to_failure, predict_rul, TRUE_EOL_CYCLE
from vehixai.decision import risk, decide

st.set_page_config(page_title="VEHIXAI", layout="wide")
st.title("VEHIXAI: Explainable Integrated Vehicle Health Management")
st.caption("Prototype on synthetic data. Not validated on real hardware.")


@st.cache_resource
def load():
    return Vehixai().train()


m = load()
st.sidebar.header("Simulate a sensor window")
state = st.sidebar.selectbox("Health state", range(4), format_func=lambda i: CLASSES[i])
sev = st.sidebar.slider("Fault severity", 0.15, 1.0, 0.7)
seed = st.sidebar.number_input("Random seed", 0, 9999, 1)
severity_fmea = st.sidebar.slider("FMEA severity (1-10)", 1, 10, 8)

w = make_window(state, sev if state else 0.0, np.random.default_rng(int(seed)))
out = m.infer(w)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Vehicle Health Index", f"{out['vhi']:.1f}", out["band"].upper())
c2.metric("Alarm", "YES" if out["alarm"] else "No")
c3.metric("Fault class", out["fault"])
c4.metric("Confidence", f"{out['confidence']:.0%}")

fig, axs = plt.subplots(1, 4, figsize=(14, 2.4))
for i, ax in enumerate(axs):
    ax.plot(w[:, i], lw=0.7); ax.set_title(CHANNELS[i])
st.pyplot(fig)

st.subheader("Why? (top feature drivers)")
for name, val in out["explanation"]:
    st.write(f"- **{name}**: {val:.3f}")

st.subheader("Remaining Useful Life (simulated run-to-failure)")
cyc = st.slider("Prediction cycle", 60, 270, 180)
c, vhi = simulate_run_to_failure()
lo, med, hi = predict_rul(c, vhi, cyc)
fig2, ax = plt.subplots(figsize=(8, 3))
ax.plot(c, vhi); ax.axhline(20, ls="--", c="r"); ax.axvline(cyc, c="gray")
ax.set_xlabel("cycle"); ax.set_ylabel("VHI")
st.pyplot(fig2)
st.write(f"True RUL **{TRUE_EOL_CYCLE - cyc}** | 5%: **{lo:.0f}** | median: **{med:.0f}** | 95%: **{hi:.0f}** cycles")

r = risk(0.8 if out["alarm"] else 0.05, severity_fmea, 0.3)
st.success(f"Recommended action: {decide(r, lo if out['alarm'] else None)}")
