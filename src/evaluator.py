"""Model evaluation metrics and comparison utilities."""
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)


def evaluate_binary_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    model_name: str = "Model",
) -> Dict[str, Any]:
    """Compute security-focused binary classification metrics (positive class = 1 / Malicious)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    roc_auc = None
    pr_auc = None
    roc_curve_data = None
    if y_prob is not None and len(np.unique(y_true)) > 1:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
        fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
        roc_curve_data = {
            "fpr": [round(float(x), 4) for x in fpr_arr[:: max(1, len(fpr_arr) // 200)]],
            "tpr": [round(float(x), 4) for x in tpr_arr[:: max(1, len(tpr_arr) // 200)]],
        }

    return {
        "model_name": model_name,
        "positive_class": 1,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "classification_report": classification_report(
            y_true, y_pred, target_names=["Normal (0)", "Malicious (1)"], zero_division=0, output_dict=True
        ),
        "roc_curve": roc_curve_data,
    }


def compare_models(results: list[Dict[str, Any]]) -> pd.DataFrame:
    """Build a side-by-side comparison DataFrame from evaluation dictionaries."""
    rows = []
    for r in results:
        rows.append(
            {
                "Model": r["model_name"],
                "Precision": r["precision"],
                "Recall": r["recall"],
                "F1-Score": r["f1_score"],
                "ROC-AUC": r["roc_auc"],
                "PR-AUC": r["pr_auc"],
                "Accuracy": r["accuracy"],
                "FPR": r["fpr"],
                "FNR": r["fnr"],
            }
        )
    return pd.DataFrame(rows)
