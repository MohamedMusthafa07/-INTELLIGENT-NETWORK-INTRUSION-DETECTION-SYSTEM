import numpy as np
from src.evaluator import evaluate_binary_classifier, compare_models


def test_evaluate_binary_classifier():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    y_prob = np.array([0.1, 0.6, 0.8, 0.9])

    res = evaluate_binary_classifier(y_true, y_pred, y_prob, model_name="TestModel")
    assert res["precision"] == 0.6667
    assert res["recall"] == 1.0
    assert res["roc_auc"] == 1.0
    assert res["confusion_matrix"] == [[1, 1], [0, 2]]

    df = compare_models([res])
    assert len(df) == 1
    assert "ROC-AUC" in df.columns
