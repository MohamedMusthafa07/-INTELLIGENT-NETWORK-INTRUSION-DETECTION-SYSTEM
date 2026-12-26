"""Report generation utilities for NIDS."""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any
import pandas as pd

from src.config import REPORTS_DIR


def save_prediction_report(df: pd.DataFrame, filename_prefix: str = "nids_predictions") -> Path:
    """Save batch prediction results to CSV with UTC timestamp."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = REPORTS_DIR / f"{filename_prefix}_{ts}.csv"
    df.to_csv(out_path, index=False)
    return out_path


def save_evaluation_report(metadata: Dict[str, Any], filename: str = "evaluation_summary.json") -> Path:
    """Save model evaluation and comparison metadata to JSON."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return out_path
