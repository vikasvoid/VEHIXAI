# Team Roles and Tasks

| Member | Role | Files they own | Branch |
|---|---|---|---|
| **Vikas R** | **Project lead, core architect** | `features.py`, `detect.py`, `health.py`, `rul.py`, `conformal.py`, `decision.py`, `pipeline.py`, `app/dashboard.py`, `README.md`, CI, repo admin | `main` + `feature/*` |
| Shetty Rithesh Santhosh | Diagnosis | `xgb_diagnoser.py` (XGBoost, SHAP, ensemble) | `feature/xgboost-shap` |
| Srujan V Gowda | Data | `datasets.py` (C-MAPSS, battery data) | `feature/real-datasets` |
| Shashidhar | Evaluation | `baselines.py`, `evaluate.py`, tests, figures | `feature/baselines-evaluation` |

Vikas reviews and merges every Pull Request and integrates each module into `pipeline.py` and the dashboard.
Open each owner's file first: the TODO checklist at the top says exactly what to build.
