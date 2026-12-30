"""Central configuration. Everything path- or environment-specific lives here."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = Path(os.getenv("RAW_DATA_PATH", ROOT / "data" / "raw" / "creditcard.csv"))
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
REPORTS_DIR = ROOT / "reports"

MODEL_PATH = MODELS_DIR / "best_model.joblib"        # fitted sklearn Pipeline (preprocess + XGBoost)
MODEL_META_PATH = MODELS_DIR / "model_meta.json"     # version, thresholds, feature list
METRICS_PATH = REPORTS_DIR / "metrics.json"          # offline evaluation (validation + test)

TARGET = "Class"
V_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", *V_FEATURES, "Amount"]   # what the API accepts (never includes Class)

# Chronological split: first 70% of time -> train, next 15% -> validation, last 15% -> test.
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
RANDOM_STATE = 42

MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0")

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'fraud.db'}")
API_URL = os.getenv("API_URL", "http://localhost:8000")
