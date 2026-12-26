"""Data ingestion and validation for UNSW-NB15 network traffic CSVs."""
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import numpy as np
import pandas as pd

from src.config import (
    TRAIN_FILE,
    TEST_FILE,
    TARGET_COL,
    LEAKAGE_AND_ID_COLS,
    MAX_UPLOAD_MB,
)


def validate_csv_file(file_path: Path, max_mb: int = MAX_UPLOAD_MB) -> None:
    """Validate that a CSV file exists, is non-empty, and within size limits."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        raise ValueError(f"Dataset file is empty: {file_path}")
    size_mb = size_bytes / (1024 * 1024)
    if size_mb > max_mb:
        raise ValueError(f"File size ({size_mb:.1f} MB) exceeds limit ({max_mb} MB).")


def load_csv(
    file_path: Path,
    sample_size: Optional[int] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load a CSV file with memory-conscious dtypes and optional stratified/random sampling."""
    validate_csv_file(file_path)
    df = pd.read_csv(file_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    if df.empty:
        raise ValueError(f"Loaded DataFrame is empty: {file_path}")

    # Downcast float64/int64 for 8GB RAM efficiency
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype(np.float32)
    for col in df.select_dtypes(include=["int64"]).columns:
        if col != TARGET_COL:
            df[col] = df[col].astype(np.int32)

    if sample_size is not None and 0 < sample_size < len(df):
        if TARGET_COL in df.columns:
            df = df.groupby(TARGET_COL, group_keys=False).apply(
                lambda x: x.sample(
                    n=max(1, int(round(sample_size * len(x) / len(df)))),
                    random_state=random_state,
                )
            ).reset_index(drop=True)
        else:
            df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
    return df


def load_train_test(
    train_path: Path = TRAIN_FILE,
    test_path: Path = TEST_FILE,
    sample_size: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load official UNSW-NB15 training and testing datasets."""
    train_df = load_csv(train_path, sample_size=sample_size)
    test_df = load_csv(test_path, sample_size=None)
    return train_df, test_df


def inspect_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Return structural, missing-value, duplicate, and class distribution summary."""
    missing_counts = df.isna().sum()
    missing_cols = {k: int(v) for k, v in missing_counts.items() if v > 0}
    num_df = df.select_dtypes(include=[np.number])
    inf_count = int(np.isinf(num_df.to_numpy()).sum()) if not num_df.empty else 0

    summary: Dict[str, Any] = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_total": int(missing_counts.sum()),
        "missing_by_column": missing_cols,
        "duplicate_rows": int(df.duplicated().sum()),
        "infinite_values": inf_count,
        "memory_mb": round(float(df.memory_usage(deep=True).sum() / (1024 * 1024)), 2),
    }
    if TARGET_COL in df.columns:
        vc = df[TARGET_COL].value_counts().to_dict()
        summary["class_distribution"] = {int(k): int(v) for k, v in vc.items()}
    return summary


def split_features_target(
    df: pd.DataFrame, target_col: str = TARGET_COL
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate features from target, dropping identifier and post-event leakage columns."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    drop_cols = [c for c in LEAKAGE_AND_ID_COLS + [target_col] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[target_col].astype(int)
    return X, y
