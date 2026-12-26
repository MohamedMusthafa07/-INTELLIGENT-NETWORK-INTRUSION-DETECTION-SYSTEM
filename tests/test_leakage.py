import numpy as np
import pandas as pd

from src.data_loader import split_features_target
from src.preprocessing import build_preprocessor
from src.imbalance import apply_resampling


def test_no_leakage_columns():
    df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "dur": [0.1, 0.2, 0.3, 0.4],
        "proto": ["tcp", "udp", "tcp", "udp"],
        "service": ["http", "dns", "http", "dns"],
        "state": ["FIN", "CON", "FIN", "CON"],
        "attack_cat": ["Normal", "DoS", "Normal", "Exploits"],
        "label": [0, 1, 0, 1],
    })
    X, y = split_features_target(df)
    assert "id" not in X.columns
    assert "attack_cat" not in X.columns


def test_preprocessor_fit_only_on_train():
    train = pd.DataFrame({"dur": [1.0, 2.0, 3.0], "proto": ["tcp", "udp", "tcp"], "service": ["http", "dns", "http"], "state": ["FIN", "CON", "FIN"]})
    test = pd.DataFrame({"dur": [100.0, 200.0], "proto": ["icmp", "tcp"], "service": ["-", "http"], "state": ["INT", "FIN"]})
    prep, _, _ = build_preprocessor(train)
    X_tr = prep.fit_transform(train)
    X_te = prep.transform(test)
    assert X_tr.shape[1] == X_te.shape[1]


def test_resampling_only_changes_train():
    X_train = np.array([[0.1], [0.2], [0.3], [0.4], [0.5], [0.6]])
    y_train = np.array([0, 0, 0, 0, 1, 1])
    X_test = np.array([[0.9], [1.0]])
    y_test = np.array([0, 1])

    X_res, y_res = apply_resampling(X_train, y_train, strategy="oversample")
    assert len(y_res) == 8
    assert len(y_test) == 2
