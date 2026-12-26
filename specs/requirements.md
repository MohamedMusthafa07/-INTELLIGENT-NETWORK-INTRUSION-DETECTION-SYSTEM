# Requirements Specification — NIDS

## 1. Problem Statement
Network administrators and security analysts need a reliable, reproducible, and interpretable Machine Learning application to analyze network flow records and classify traffic as **Normal** or **Malicious**. Offline dataset predictions must be clearly distinguished from live network protection.

## 2. Product Vision
**NIDS — Intelligent Network Threat Detection & Analysis Platform** is a modular Python + Streamlit cybersecurity analytics application built for SAM AI Technologies (Machine Learning Internship, Task 5). It provides end-to-end data ingestion, validation, preprocessing, imbalance handling, Random Forest & XGBoost training, evaluation, explainability, batch threat detection, and reporting.

## 3. Functional Requirements (Traceable)
| ID | Requirement | Priority |
|---|---|---|
| R1 | Build a Machine Learning network intrusion detection model | Mandatory |
| R2 | Use an appropriate, verified network intrusion detection dataset (UNSW-NB15) | Mandatory |
| R3 | Perform feature engineering and data preprocessing (fit on train only) | Mandatory |
| R4 | Implement Random Forest Classifier | Mandatory |
| R5 | Implement XGBoost Classifier | Mandatory |
| R6 | Classify Normal (0) and Malicious (1) network traffic | Mandatory |
| R7 | Handle imbalanced datasets (resampling/weighting on training data only) | Mandatory |
| R8 | Evaluate using Precision, Recall, F1-score, ROC-AUC (+ Confusion Matrix, Accuracy, FPR, FNR) | Mandatory |
| R9 | Provide model evaluation and side-by-side comparison | Mandatory |
| R10 | Identify important features influencing predictions | Mandatory |
| R11 | Provide 7-page enterprise cybersecurity dashboard in Streamlit | Mandatory |
| R12 | Support batch CSV upload, schema validation, prediction, filtering, and report export | Mandatory |

## 4. Non-Functional Requirements
- **Resource Optimisation**: Runs on CPU within 8GB RAM (Intel i5, integrated graphics). Memory-conscious dtypes and configurable sample sizes.
- **Security**: Safe file upload validation (CSV only, size limit), no code execution on uploaded content, safe model loading via `joblib`, no offensive capabilities.
- **Reproducibility**: Fixed random seeds (`RANDOM_STATE = 42`), persisted preprocessing pipelines and model metadata.
- **Testing**: Automated Pytest suite covering data pipeline, leakage prevention, models, metrics, and application workflows.

## 5. Limitations
- Offline batch analysis of flow-level CSV records; not a live packet sniffer, firewall, or IPS.
- Binary classification (`Normal` vs `Malicious`) unless explicitly trained for multiclass.
