"""Preprocessing and feature engineering pipeline for NIDS."""
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_COLS


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Replace infinite values with NaN and ensure consistent types."""
    cleaned = df.copy()
    num_cols = cleaned.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        cleaned[num_cols] = cleaned[num_cols].replace([np.inf, -np.inf], np.nan)
    for col in CATEGORICAL_COLS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip().replace({"": "unknown", "nan": "unknown"})
    return cleaned


def build_preprocessor(X_train: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """Build a scikit-learn ColumnTransformer fitted only on training schema."""
    cat_cols = [c for c in CATEGORICAL_COLS if c in X_train.columns]
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )
    return preprocessor, num_cols, cat_cols


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Extract output feature names from a fitted ColumnTransformer."""
    names: List[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "remainder" and trans == "drop":
            continue
        if hasattr(trans, "get_feature_names_out"):
            names.extend(list(trans.get_feature_names_out(cols)))
        else:
            names.extend(list(cols))
    return names
