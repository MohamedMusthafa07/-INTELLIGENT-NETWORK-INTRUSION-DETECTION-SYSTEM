import pandas as pd
import pytest

from src.config import TEST_FILE, MODELS_DIR
from src.data_loader import load_csv
from src.predictor import predict_batch
from src.reporting import save_prediction_report


def test_batch_prediction_and_report_export(tmp_path):
    if not (MODELS_DIR / "xgboost.joblib").exists() or not TEST_FILE.exists():
        pytest.skip("Trained model or test dataset not present.")

    df = load_csv(TEST_FILE, sample_size=50)
    res = predict_batch(df, model_key="XGBoost")
    assert "predicted_label" in res.columns
    assert "predicted_class" in res.columns
    assert "malicious_probability" in res.columns
    assert len(res) == len(df)

    out_path = save_prediction_report(res, filename_prefix="pytest_check")
    assert out_path.exists()
    out_path.unlink(missing_ok=True)


def test_empty_dataframe_raises():
    with pytest.raises(ValueError):
        predict_batch(pd.DataFrame(), model_key="XGBoost")
