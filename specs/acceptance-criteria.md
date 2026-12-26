# Acceptance Criteria & Traceability Matrix

| Req ID | Criterion | Verification Method | Status |
|---|---|---|---|
| R1 | ML NIDS model built | `src/trainer.py` + `tests/test_models.py` | Pending |
| R2 | Verified dataset (UNSW-NB15) | `data/raw/` + `src/data_loader.py` | Pending |
| R3 | Feature engineering & preprocessing | `src/preprocessing.py` + `tests/test_pipeline.py` | Pending |
| R4 | Random Forest implemented | `src/trainer.py` + `tests/test_models.py` | Pending |
| R5 | XGBoost implemented | `src/trainer.py` + `tests/test_models.py` | Pending |
| R6 | Normal vs Malicious classification | `src/predictor.py` + `tests/test_app.py` | Pending |
| R7 | Imbalanced dataset handling | `src/imbalance.py` + `tests/test_leakage.py` | Pending |
| R8 | Precision, Recall, F1, ROC-AUC | `src/evaluator.py` + `tests/test_metrics.py` | Pending |
| R9 | Model evaluation & comparison | `reports/evaluation_summary.json` + UI Page 3/5 | Pending |
| R10 | Feature importance | `src/explainability.py` + UI Page 5 | Pending |
