"""Single source of truth for paths, features and thresholds."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "heart_iot_synthetic.csv"
MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "model.joblib"
METADATA_FILE = MODEL_DIR / "metadata.json"

SEED = 42
HISTORY_MINUTES = 10     # history features average the readings from this many minutes
TARGET_RECALL = 0.90     # the decision threshold is chosen to reach this recall
HIGH_RISK = 0.80         # probability at which a flagged reading counts as "high" and alerts

DEMOGRAPHICS = ["age", "sex"]
VITALS = [
    "heart_rate_bpm", "spo2_percent", "body_temperature_c",
    "systolic_bp_mmhg", "diastolic_bp_mmhg", "activity_level",
]
HISTORY_SOURCES = [
    "heart_rate_bpm", "spo2_percent", "systolic_bp_mmhg", "diastolic_bp_mmhg", "activity_level",
]
HISTORY_FEATURES = [f"{name}_avg" for name in HISTORY_SOURCES]
FEATURES = DEMOGRAPHICS + VITALS + HISTORY_FEATURES

# Two models. The sensors on the target wearable cannot measure blood pressure, and median-filling
# it makes the full model call everyone low risk, so readings without it get their own model.
BLOOD_PRESSURE = ["systolic_bp_mmhg", "diastolic_bp_mmhg"]
VARIANTS = {
    "full": FEATURES,
    "wearable": [n for n in FEATURES if n.removesuffix("_avg") not in BLOOD_PRESSURE],
}

# Direction each input may move the risk, enforced on tree models: +1 up, -1 down, 0 free.
_DIRECTION = {"age": 1, "heart_rate_bpm": 1, "spo2_percent": -1,
              "systolic_bp_mmhg": 1, "diastolic_bp_mmhg": 1}


def monotone(features: list[str]) -> list[int]:
    return [_DIRECTION.get(name.removesuffix("_avg"), 0) for name in features]


# Accepted input ranges. Anything outside is a sensor fault, not a patient.
VALID_RANGES = {
    "age": (18, 120),
    "sex": (0, 1),
    "heart_rate_bpm": (20, 250),
    "spo2_percent": (50, 100),
    "body_temperature_c": (30, 45),
    "systolic_bp_mmhg": (50, 260),
    "diastolic_bp_mmhg": (30, 180),
    "activity_level": (0, 3),
}

LABELS = {
    "age": "Age",
    "sex": "Sex",
    "heart_rate_bpm": "Heart rate",
    "spo2_percent": "SpO2",
    "body_temperature_c": "Temperature",
    "systolic_bp_mmhg": "Systolic BP",
    "diastolic_bp_mmhg": "Diastolic BP",
    "activity_level": "Activity level",
    "heart_rate_bpm_avg": "Heart rate (recent avg)",
    "spo2_percent_avg": "SpO2 (recent avg)",
    "systolic_bp_mmhg_avg": "Systolic BP (recent avg)",
    "diastolic_bp_mmhg_avg": "Diastolic BP (recent avg)",
    "activity_level_avg": "Activity (recent avg)",
}


def database_path() -> Path:
    return Path(os.getenv("HEART_DB", ROOT / "data" / "monitor.db"))
