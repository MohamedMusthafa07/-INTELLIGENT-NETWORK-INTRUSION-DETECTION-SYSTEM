# NIDS — Intelligent Network Threat Detection & Analysis Platform

**SAM AI Technologies — Machine Learning Internship (Task 5)**

## 1. Project Overview
NIDS is a modular, CPU-efficient Machine Learning cybersecurity analytics platform that analyzes network flow records and classifies traffic into **Normal (0)** or **Malicious (1)** using **Random Forest** and **XGBoost** classifiers.

## 2. Dataset & License
- **Dataset**: UNSW-NB15 (Cyber Range Lab, UNSW Canberra)
- **Official Split**: `UNSW_NB15_training-set.csv` (175,341 records) & `UNSW_NB15_testing-set.csv` (82,332 records)
- **License**: Free for academic research purposes in perpetuity (UNSW Canberra).

## 3. Architecture
- `src/config.py`: Centralised configuration, paths, and schema constants
- `src/data_loader.py`: Memory-conscious CSV ingestion, validation, and inspection
- `src/preprocessing.py`: Cleaning, `inf`/`NaN` handling, and train-only `ColumnTransformer`
- `src/imbalance.py`: Class distribution analysis and train-only imbalance handling
- `src/trainer.py`: Random Forest & XGBoost training, metadata, and `joblib` persistence
- `src/evaluator.py`: Precision, Recall, F1-score, ROC-AUC, PR-AUC, Confusion Matrix, FPR/FNR
- `src/explainability.py`: Feature importance extraction and model comparison
- `src/predictor.py`: Batch inference and schema validation
- `src/reporting.py`: CSV and JSON report export
- `app/main.py`: 7-page enterprise cybersecurity dashboard (Streamlit)
- `tests/`: Automated Pytest suite

## 4. Installation & Execution
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run tests
PYTHONPATH=. pytest -v

# Launch dashboard
PYTHONPATH=. streamlit run app/main.py
```

## 5. Verified Evaluation Results (Official UNSW-NB15 Test Set, 82,332 rows)
| Model | Precision | Recall | F1-Score | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| Random Forest | 0.8739 | 0.9695 | 0.9192 | 0.9843 | 0.9062 |
| XGBoost | 0.8860 | 0.9617 | 0.9223 | 0.9848 | 0.9108 |

## 6. Limitations
- Offline batch analysis of flow-level CSV records; not a live packet sniffer, firewall, or IPS.
- Binary classification (`Normal` vs `Malicious`).
