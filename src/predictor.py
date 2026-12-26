"""Batch prediction and schema validation for NIDS."""
import json
from pathlib import Path
from typing import Dict, Any, Tuple
import joblib
import pandas as pd

from src.config import MODELS_DIR, CLASS_NAMES, TARGET_COL
from src.preprocessing import clean_features


def load_artifacts(model_key: str, models_dir: Path = MODELS_DIR) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load persisted preprocessor, model, and metadata safely."""
    model_map = {
        "Random Forest": "random_forest.joblib",
        "XGBoost": "xgboost.joblib",
    }
    if model_key not in model_map:
        raise ValueError(f"Unsupported model: {model_key}")

    prep_path = models_dir / "preprocessor.joblib"
    model_path = models_dir / model_map[model_key]
    meta_path = models_dir / "metadata.json"

    if not prep_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            f"Trained artifacts for '{model_key}' not found in {models_dir}. Please train models first."
        )

    preprocessor = joblib.load(prep_path)
    model = joblib.load(model_path)
    metadata = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    return preprocessor, model, metadata


def predict_batch(
    df: pd.DataFrame,
    model_key: str = "XGBoost",
    models_dir: Path = MODELS_DIR,
) -> pd.DataFrame:
    """Validate input schema, run batch predictions, and return results DataFrame."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    preprocessor, model, metadata = load_artifacts(model_key, models_dir=models_dir)
    expected_cols = metadata.get("raw_feature_columns")
    if expected_cols:
        missing = [c for c in expected_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing[:10]}")
        X_raw = df[expected_cols].copy()
    else:
        X_raw = df.copy()

    X_clean = clean_features(X_raw)
    X_proc = preprocessor.transform(X_clean)

    preds = model.predict(X_proc)
    probs = model.predict_proba(X_proc)[:, 1] if hasattr(model, "predict_proba") else None

    result = df.copy()
    result["predicted_label"] = preds.astype(int)
    result["predicted_class"] = [CLASS_NAMES.get(int(p), str(p)) for p in preds]
    if probs is not None:
        result["malicious_probability"] = probs.round(4)
    if TARGET_COL in df.columns:
        result["ground_truth_label"] = df[TARGET_COL]
    return result
