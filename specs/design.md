# Technical Architecture & Design

## 1. Modular Structure
```
nids-project/
├── src/
│   ├── config.py              # Centralised paths, seeds, constants, schema
│   ├── data_loader.py         # CSV ingestion, validation, memory-conscious loading
│   ├── preprocessing.py       # Cleaning, inf/nan handling, ColumnTransformer pipeline
│   ├── imbalance.py           # Class distribution analysis & imbalance handling (train-only)
│   ├── trainer.py             # Random Forest & XGBoost training, metadata, persistence
│   ├── evaluator.py           # Precision, Recall, F1, ROC-AUC, Confusion Matrix, PR-AUC
│   ├── explainability.py      # Feature importance (RF, XGBoost) & comparative analysis
│   ├── predictor.py           # Batch inference, schema validation, probability outputs
│   └── reporting.py           # CSV & JSON/Markdown report generation
├── app/
│   ├── main.py                # Streamlit entry point & navigation
│   ├── styles.py              # Enterprise dark-navy cybersecurity theme
│   └── pages/                 # 7 functional dashboard pages
├── tests/                     # Pytest unit, integration, leakage & app tests
├── data/                      # Local raw/processed data (gitignored)
├── models/                    # Saved joblib models & metadata (gitignored)
├── reports/                   # Generated EDA & evaluation reports
└── specs/                     # SDD specifications & ADRs
```

## 2. Pipeline & Leakage Prevention
- `ColumnTransformer` with `SimpleImputer(strategy="median")` + `StandardScaler()` for numerical features, and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` for categorical features (`proto`, `service`, `state`).
- Fitted **only** on `X_train`. Applied via `.transform()` to `X_test` and inference CSVs.
- Imbalance handling (`class_weight="balanced"` / `scale_pos_weight` and optional train-only SMOTE/undersampling comparison) applied **only** to training data.
