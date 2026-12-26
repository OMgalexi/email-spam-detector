from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "emails.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "spam_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

TEXT_COLUMN = "text"
LABEL_COLUMN = "label"

LABEL_MAP = {
    "ham": 0,
    "not spam": 0,
    "0": 0,
    0: 0,
    "spam": 1,
    "1": 1,
    1: 1,
}

RANDOM_STATE = 42
TEST_SIZE = 0.2
