# Test Plan (Pytest)

1. `tests/test_pipeline.py`: Valid CSV ingestion, missing values, duplicate records, infinite values, incorrect columns, invalid labels.
2. `tests/test_leakage.py`: Preprocessing fit boundaries (train-only), no target/id leakage (`id`, `attack_cat` excluded), resampling boundaries (train-only), test set independence.
3. `tests/test_models.py`: Random Forest & XGBoost training, prediction output shapes/types, model saving/loading via `joblib`, reproducibility with fixed seed.
4. `tests/test_metrics.py`: Precision, Recall, F1-score, ROC-AUC, Confusion Matrix calculations.
5. `tests/test_app.py`: Valid upload, empty upload, unsupported format, missing features, invalid input, missing model, prediction workflow, report export.
