import numpy as np
import joblib

from src.trainer import train_random_forest, train_xgboost


def test_rf_and_xgb_training_and_persistence(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 8))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    rf = train_random_forest(X, y, n_estimators=10, max_depth=5)
    xgb = train_xgboost(X, y, n_estimators=10, max_depth=3)

    assert rf.predict(X).shape == (100,)
    assert xgb.predict(X).shape == (100,)
    assert rf.predict_proba(X).shape == (100, 2)
    assert xgb.predict_proba(X).shape == (100, 2)

    rf_path = tmp_path / "rf.joblib"
    joblib.dump(rf, rf_path)
    rf_loaded = joblib.load(rf_path)
    assert np.array_equal(rf.predict(X), rf_loaded.predict(X))
