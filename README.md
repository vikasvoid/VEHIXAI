# VEHIXAI
VEHIXAI is an explainable, uncertainty-aware AI framework for Integrated Vehicle Health Management, combining machine learning, signal processing and multi-sensor analytics to detect faults early, assess vehicle health, predict Remaining Useful Life (RUL), and drive risk-based predictive maintenance for safer, more reliable vehicles.


## Run the 3D scroll website (new)

```bash
pip install -r requirements.txt
python web/server.py
```

Open http://localhost:5000 (the 3D engine is built in; GSAP scroll effects and Google Fonts load from CDNs, so use internet for the full effect).
The original Streamlit dashboard still works: `streamlit run app/dashboard.py`.
