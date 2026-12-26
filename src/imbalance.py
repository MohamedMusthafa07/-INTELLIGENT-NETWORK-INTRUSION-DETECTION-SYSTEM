"""Class imbalance analysis and training-only resampling strategies."""
from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

from src.config import RANDOM_STATE


def analyze_class_distribution(y: pd.Series | np.ndarray) -> Dict[str, Any]:
    """Compute class counts, percentages, and imbalance ratio."""
    series = pd.Series(y)
    counts = series.value_counts().sort_index()
    total = int(len(series))
    dist = {int(k): int(v) for k, v in counts.items()}
    pct = {int(k): round(float(v) / total * 100.0, 2) for k, v in counts.items()} if total > 0 else {}
    majority = max(dist.values()) if dist else 0
    minority = min(dist.values()) if dist else 0
    ratio = round(majority / minority, 3) if minority > 0 else float("inf")
    return {
        "total": total,
        "counts": dist,
        "percentages": pct,
        "imbalance_ratio": ratio,
    }


def apply_resampling(
    X_train: np.ndarray,
    y_train: np.ndarray,
    strategy: str = "class_weight",
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply resampling strictly to training data.

    Supported strategies:
      - 'none' or 'class_weight': returns X_train, y_train unchanged (models use class_weight / scale_pos_weight).
      - 'undersample': RandomUnderSampler on training data.
      - 'oversample': RandomOverSampler on training data.
      - 'smote': SMOTE on training data.
    """
    strategy = strategy.lower().strip()
    if strategy in ("none", "class_weight"):
        return X_train, y_train
    if strategy == "undersample":
        sampler = RandomUnderSampler(random_state=random_state)
        return sampler.fit_resample(X_train, y_train)
    if strategy == "oversample":
        sampler = RandomOverSampler(random_state=random_state)
        return sampler.fit_resample(X_train, y_train)
    if strategy == "smote":
        sampler = SMOTE(random_state=random_state)
        return sampler.fit_resample(X_train, y_train)
    raise ValueError(f"Unsupported resampling strategy: {strategy}")
