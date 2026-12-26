import numpy as np
import pandas as pd
import pytest

from src.data_loader import validate_csv_file, inspect_dataframe, split_features_target
from src.preprocessing import clean_features


def test_validate_empty_and_missing(tmp_path):
    missing = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError):
        validate_csv_file(missing)

    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(ValueError):
        validate_csv_file(empty)


def test_inspect_and_clean_inf_nan():
    df = pd.DataFrame({
        "id": [1, 2, 2],
        "dur": [0.1, np.inf, 0.2],
        "proto": ["tcp", " ", "udp"],
        "service": ["http", "dns", "http"],
        "state": ["FIN", "CON", "FIN"],
        "attack_cat": ["Normal", "DoS", "Normal"],
        "label": [0, 1, 0],
    })
    summary = inspect_dataframe(df)
    assert summary["rows"] == 3
    assert summary["infinite_values"] == 1

    X, y = split_features_target(df)
    assert "id" not in X.columns
    assert "attack_cat" not in X.columns
    assert "label" not in X.columns
    assert len(y) == 3

    cleaned = clean_features(X)
    assert not np.isinf(cleaned["dur"]).any()
    assert cleaned["proto"].iloc[1] == "unknown"
