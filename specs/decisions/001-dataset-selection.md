# ADR-001: Selection of UNSW-NB15 as Primary Dataset

- **Status**: Accepted
- **Context**: Need a real, licensed, benchmark NIDS dataset suitable for an 8GB RAM laptop.
- **Decision**: Select UNSW-NB15 (`UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv`).
- **Consequences**: Fits in ~45 MB, provides official train/test split, 42 flow features + binary `label`, and avoids memory exhaustion on 8GB RAM.
