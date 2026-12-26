"""Model training, persistence, and metadata management for Random Forest and XGBoost."""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.config import MODELS_DIR, RANDOM_STATE
from src.data_loader import load_train_test, split_features_target
from src.preprocessing import clean_features, build_preprocessor, get_feature_names
from src.imbalance import analyze_class_distribution, apply_resampling
from src.evaluator import evaluate_binary_classifier
from src.explainability import extract_feature_importance


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: Optional[int] = 20,
    use_class_weight: bool = True,
    random_state: int = RANDOM_STATE,
) -> RandomForestClassifier:
    """Train a CPU-efficient Random Forest classifier."""
    cw = "balanced" if use_class_weight else None
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=cw,
        n_jobs=2,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)
    return clf


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 150,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    use_scale_pos_weight: bool = True,
    random_state: int = RANDOM_STATE,
) -> XGBClassifier:
    """Train a CPU-efficient XGBoost classifier."""
    pos_count = int(np.sum(y_train == 1))
    neg_count = int(np.sum(y_train == 0))
    spw = float(neg_count / pos_count) if (use_scale_pos_weight and pos_count > 0) else 1.0

    clf = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        scale_pos_weight=spw,
        n_jobs=2,
        random_state=random_state,
        eval_metric="logloss",
        tree_method="hist",
    )
    clf.fit(X_train, y_train)
    return clf


def run_full_training_pipeline(
    sample_size: Optional[int] = None,
    imbalance_strategy: str = "class_weight",
    rf_params: Optional[Dict[str, Any]] = None,
    xgb_params: Optional[Dict[str, Any]] = None,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Execute end-to-end training, evaluation, explainability, and persistence."""
    train_df, test_df = load_train_test(sample_size=sample_size)
    X_train_raw, y_train = split_features_target(train_df)
    X_test_raw, y_test = split_features_target(test_df)

    X_train_clean = clean_features(X_train_raw)
    X_test_clean = clean_features(X_test_raw)

    preprocessor, num_cols, cat_cols = build_preprocessor(X_train_clean)
    X_train_proc = preprocessor.fit_transform(X_train_clean)
    X_test_proc = preprocessor.transform(X_test_clean)
    feature_names = get_feature_names(preprocessor)

    train_dist_before = analyze_class_distribution(y_train)
    X_train_res, y_train_res = apply_resampling(
        X_train_proc, y_train.to_numpy(), strategy=imbalance_strategy
    )
    train_dist_after = analyze_class_distribution(y_train_res)

    use_cw = imbalance_strategy == "class_weight"
    rf_cfg = rf_params or {}
    xgb_cfg = xgb_params or {}

    rf_model = train_random_forest(
        X_train_res, y_train_res, use_class_weight=use_cw, **rf_cfg
    )
    xgb_model = train_xgboost(
        X_train_res, y_train_res, use_scale_pos_weight=use_cw, **xgb_cfg
    )

    rf_pred = rf_model.predict(X_test_proc)
    rf_prob = rf_model.predict_proba(X_test_proc)[:, 1]
    rf_eval = evaluate_binary_classifier(y_test.to_numpy(), rf_pred, rf_prob, "Random Forest")

    xgb_pred = xgb_model.predict(X_test_proc)
    xgb_prob = xgb_model.predict_proba(X_test_proc)[:, 1]
    xgb_eval = evaluate_binary_classifier(y_test.to_numpy(), xgb_pred, xgb_prob, "XGBoost")

    rf_fi = extract_feature_importance(rf_model, feature_names, top_n=20).to_dict(orient="records")
    xgb_fi = extract_feature_importance(xgb_model, feature_names, top_n=20).to_dict(orient="records")

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")
    joblib.dump(rf_model, models_dir / "random_forest.joblib")
    joblib.dump(xgb_model, models_dir / "xgboost.joblib")

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "UNSW-NB15",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "raw_feature_columns": list(X_train_raw.columns),
        "processed_feature_count": len(feature_names),
        "imbalance_strategy": imbalance_strategy,
        "train_distribution_before": train_dist_before,
        "train_distribution_after": train_dist_after,
        "evaluations": {
            "Random Forest": rf_eval,
            "XGBoost": xgb_eval,
        },
        "feature_importance": {
            "Random Forest": rf_fi,
            "XGBoost": xgb_fi,
        },
    }
    with open(models_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata
