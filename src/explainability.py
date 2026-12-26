"""Model explainability and feature importance extraction."""
from typing import List, Dict, Any
import numpy as np
import pandas as pd


def extract_feature_importance(
    model: Any,
    feature_names: List[str],
    top_n: int = 20,
) -> pd.DataFrame:
    """Extract sorted feature importances from tree-based models (RF / XGBoost)."""
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Model does not expose feature_importances_.")
    importances = np.asarray(model.feature_importances_, dtype=float)
    if len(importances) != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: {len(importances)} importances vs {len(feature_names)} names."
        )
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
    df["importance"] = df["importance"].round(6)
    return df


def compare_feature_importances(
    rf_df: pd.DataFrame,
    xgb_df: pd.DataFrame,
    top_n: int = 15,
) -> pd.DataFrame:
    """Merge and compare top feature importances between Random Forest and XGBoost."""
    rf_renamed = rf_df.rename(columns={"importance": "rf_importance"})
    xgb_renamed = xgb_df.rename(columns={"importance": "xgb_importance"})
    merged = pd.merge(rf_renamed, xgb_renamed, on="feature", how="outer").fillna(0.0)
    merged["mean_importance"] = (merged["rf_importance"] + merged["xgb_importance"]) / 2.0
    return merged.sort_values("mean_importance", ascending=False).head(top_n).reset_index(drop=True)
