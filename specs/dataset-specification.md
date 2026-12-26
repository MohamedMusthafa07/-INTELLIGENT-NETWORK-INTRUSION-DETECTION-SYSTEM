# Dataset Specification — UNSW-NB15 vs CIC-IDS2017

## 1. Candidate Evaluation
| Criterion | CIC-IDS2017 | UNSW-NB15 |
|---|---|---|
| Origin | Canadian Institute for Cybersecurity (UNB) | Cyber Range Lab, UNSW Canberra |
| License / Terms | Academic / research use | Free academic research use in perpetuity (UNSW Canberra) |
| Size (CSV) | ~800+ MB (8 files, ~2.83M rows) | ~45 MB (official train/test split: 175,341 + 82,332 rows) |
| 8GB RAM Suitability | Requires chunking/subsampling | Fits comfortably in 8GB RAM |
| Features | ~78–79 flow features | 42 network flow features + `id`, `attack_cat`, `label` |
| Target | `Label` (BENIGN / attack types) | `label` (0 = Normal, 1 = Attack), `attack_cat` |

## 2. Selected Primary Dataset: UNSW-NB15
- **Files**: `UNSW_NB15_training-set.csv` (175,341 rows) and `UNSW_NB15_testing-set.csv` (82,332 rows).
- **Justification**: Official pre-configured train/test split prevents random-split temporal/session leakage, fits easily in 8GB RAM, and contains modern attack families (Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance, Shellcode, Worms) alongside normal traffic.
- **Leakage Controls**: Drop `id` (record identifier) and `attack_cat` (post-event attack category) from features when training binary `label` classifier. Fit all encoders/scalers/imputers strictly on training data.

## 3. Fallback Procedure
If `UNSW_NB15_training-set.csv` or `UNSW_NB15_testing-set.csv` is unavailable from the primary mirror, use the secondary verified mirror (GitHub `Nir-J/ML-Projects` or HuggingFace `Mouwiya/UNSW-NB15`). Never silently substitute synthetic data.
