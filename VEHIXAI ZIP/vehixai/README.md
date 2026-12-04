# VEHIXAI: Explainable, Uncertainty-Aware AI for Integrated Vehicle Health Management

![CI](https://github.com/YOUR-USERNAME/vehixai/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11+-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Mini Project (BCS506), Batch 3, 2026-27, Dept. of CSE, BMS Institute of Technology and Management (VTU).
Aligned with **DRDO-ADE Research Problem #6: Integrated Vehicle Health Management (IVHM)**.

> **Status:** research prototype at TRL 2-3. All results are on **synthetic data**; no claims about real hardware.

## What it does
Sensor data -> clean -> features -> anomaly -> diagnosis -> health index -> RUL -> maintenance decision.

| Layer | Module | Method |
|---|---|---|
| L1 Sensing | `data.py` | Synthetic vibration / temperature / voltage / current |
| L2 Clean | `features.py` | Kalman filter denoising |
| L3 Features | `features.py` | FFT band energy, Haar wavelet, RMS, kurtosis, crest factor, spectral entropy |
| L4 Detect | `detect.py` | PCA + Isolation Forest (trained on healthy data only) |
| L5 Diagnose | `diagnose.py` | Random Forest + feature-attribution explanation |
| L6 Prognose | `health.py`, `rul.py` | Vehicle Health Index; bootstrap-ensemble RUL with 5%/95% bounds |
| L7 Decide | `conformal.py` | Calibrated RUL lower bound (our contribution) |
| L7 Decide | `decision.py` | Risk = P(fail) x severity x (1 - detectability) -> 4 actions |

Planned (see roadmap): LSTM/GRU/Transformer RUL, XGBoost, LSTM autoencoder, SHAP, PINN losses, edge deployment (ONNX/TFLite).

## Quick start
```bash
git clone https://github.com/YOUR-USERNAME/vehixai.git
cd vehixai
python -m venv .venv
.venv\Scripts\activate        # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python run_demo.py            # terminal demo
streamlit run app/dashboard.py   # interactive dashboard
pytest -q                     # tests
```

## Project structure
```
vehixai/
├── src/vehixai/      # core library (one file per pipeline layer)
├── app/dashboard.py  # Streamlit dashboard
├── tests/            # pytest tests
├── docs/             # report PDF, slides, screenshots
├── run_demo.py       # end-to-end terminal demo
└── .github/workflows/ci.yml   # automatic tests on every push
```

## Our contribution: conformally calibrated safety lower bound for RUL
Our proof-of-concept showed bootstrap RUL bands were over-confident (90% band covered truth at only 2 of 5 checkpoints,
and the lower bound sometimes sat above the true RUL, i.e. a too-late warning). `src/vehixai/conformal.py` applies
split-conformal calibration across simulated units so the maintenance trigger is a *safe* lower bound with a
finite-sample coverage guarantee (for exchangeable units). Run `python experiments/conformal_demo.py` for the
before/after result and plot (`docs/figures/conformal.png`). Conformal prediction itself is an existing technique;
our contribution is applying a normalised one-sided version to the RUL lower bound that drives the L7 decision engine.
Results are on simulated units only.

## Roadmap
- [x] Phase 1: Synopsis, literature, architecture (Review 1)
- [x] Prototype: synthetic data, detection, diagnosis, VHI, RUL, decision engine, dashboard
- [ ] Phase 2: NASA C-MAPSS + battery-ageing datasets, Simulink fault injection
- [ ] Phase 3: XGBoost, LSTM autoencoder, SHAP
- [ ] Phase 4: Transformer RUL, MC-Dropout, conformal calibration
- [ ] Phase 5: Raspberry Pi / Jetson edge demo, quantised models

## Known limitations
Synthetic data only; RUL bands can be over-confident (calibration planned); thresholds are initial values.
Decision support for maintenance staff, not a certified safety controller.

## Team
Srujan V Gowda, Vikas R, Shetty Rithesh Santhosh, Shashidhar. Guide: Dr. Arunakumari B N.

## License
MIT. See [LICENSE](LICENSE). Unpublished student work, not peer reviewed.
