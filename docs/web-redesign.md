# Web front end redesign

Model code in `src/vehixai/` is **unchanged**. Everything new lives in `web/`.

| File | What it does |
|---|---|
| `web/server.py` | Flask app. Trains VEHIXAI at start-up and serves `/api/meta`, `/api/infer`, `/api/rul` plus the site. |
| `web/static/index.html` | Page structure: hero, sense, 7-layer pipeline, diagnose, test bench, SHAP, predict, decide, proof, ensemble and tests, viva guide, credits. |
| `web/static/styles.css` | Visual design (health colours green/amber/orange/red carry meaning). |
| `web/static/scene2.js` | Raw-WebGL particle drivetrain (no Three.js, works offline). ~75k particles assemble out of a storm; scroll flies the camera; sensor streams flow in; cursor repels particles; the model output makes the bearing shake, rotor overheat or windings flicker. |
| `web/static/lab.js` | Test bench ported from the Netlify demo: scenario presets, four sensor sliders, live oscilloscope, SHAP views, soft-voting ensemble, confusion matrix, viva guide. Runs in the browser and drives the 3D machine. Edit `TESTS_LABEL` at the top to change the tests badge. |
| `web/static/app.js` | Calls the API, draws live sensor traces, gauge, RUL chart, decision ladder, GSAP scroll effects. |
| `tests/test_web.py` | API smoke tests. |

Also changed: `requirements.txt` (added flask), `README.md` (run instructions).
`app/dashboard.py` (Streamlit) is kept as a fallback.

Edit team and guide names in the `<footer>` of `web/static/index.html`.
