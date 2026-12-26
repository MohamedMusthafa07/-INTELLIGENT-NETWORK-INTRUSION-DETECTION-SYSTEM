"""Centralised configuration for the NIDS platform."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

TRAIN_FILE = DATA_RAW_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_RAW_DIR / "UNSW_NB15_testing-set.csv"

RANDOM_STATE = 42
TARGET_COL = "label"
LEAKAGE_AND_ID_COLS = ["id", "attack_cat"]
CATEGORICAL_COLS = ["proto", "service", "state"]

MAX_UPLOAD_MB = 200
CLASS_NAMES = {0: "Normal", 1: "Malicious"}

for _dir in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
