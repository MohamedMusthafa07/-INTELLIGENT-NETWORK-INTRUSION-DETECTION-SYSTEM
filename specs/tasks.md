# Implementation Breakdown & Tasks

| Task ID | Description | Dependencies | Expected Files | Status |
|---|---|---|---|---|
| T1 | Workspace & Python venv setup | None | `requirements.txt`, `.gitignore` | Pending |
| T2 | Dataset acquisition & validation | T1 | `data/raw/UNSW_NB15_*.csv` | Pending |
| T3 | Centralised config & data loader | T1 | `src/config.py`, `src/data_loader.py` | Pending |
| T4 | Preprocessing & feature engineering | T3 | `src/preprocessing.py` | Pending |
| T5 | Class imbalance management | T4 | `src/imbalance.py` | Pending |
| T6 | ML training (RF & XGBoost) & persistence | T5 | `src/trainer.py` | Pending |
| T7 | Evaluation & explainability | T6 | `src/evaluator.py`, `src/explainability.py` | Pending |
| T8 | Batch prediction & reporting | T6 | `src/predictor.py`, `src/reporting.py` | Pending |
| T9 | 7-page Streamlit cybersecurity dashboard | T7, T8 | `app/main.py`, `app/styles.py`, `app/pages/*` | Pending |
| T10 | Pytest suite (data, leakage, models, app) | T3–T9 | `tests/test_*.py` | Pending |
| T11 | Final verification, README & traceability | T10 | `README.md`, `specs/acceptance-criteria.md` | Pending |
