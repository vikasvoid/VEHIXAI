# Contributing to VEHIXAI

1. Create an **Issue** for the task (or pick an existing one).
2. Create a branch: `git checkout -b feature/short-name` (e.g. `feature/shap-explainer`).
3. Make small commits with clear messages: `Add XGBoost diagnoser`.
4. Run `pytest -q` before pushing.
5. Push and open a **Pull Request** to `main`. Another teammate reviews and merges.
6. Never commit directly to `main`. Never commit datasets, secrets, or `.venv`.

Code style: type hints where useful, one module per pipeline layer, docstrings on public functions.
