"""Synthetic development data. NOT patient data and not evidence of anything clinical.

Run with: python -m heart.data
"""

import json

import numpy as np
import pandas as pd

from .config import DATASET, SEED, VALID_RANGES

SUMMARY = DATASET.with_name("dataset_summary.json")
LABEL_CUT = 0.43  # score above which a reading is "higher risk"; gives roughly balanced classes


def generate(n_rows: int = 20_000, n_patients: int = 1_000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    patient = np.sort(rng.integers(0, n_patients, n_rows))

    # Fixed per patient: demographics and a hidden baseline risk.
    age = np.clip(rng.normal(60, 15, n_patients), 30, 85).astype(int)[patient]
    sex = rng.binomial(1, 0.55, n_patients)[patient]
    latent = rng.beta(2, 5, n_patients)[patient]

    n = n_rows
    activity = rng.choice(4, n, p=[0.4, 0.35, 0.2, 0.05])
    active = activity >= 2
    hr = np.clip(70 + age * 0.1 + latent * 20 + activity * 15 + rng.normal(0, 5, n), 40, 150)
    ecg_hr = np.clip(hr + rng.normal(0, 3, n), 40, 150)
    spo2 = np.clip(rng.normal(np.where(latent > 0.7, 96, 97.5), 1.5), 90, 100)
    temperature = np.clip(rng.normal(36.7, 0.3, n), 35.5, 38.5)
    systolic = np.clip(120 + age * 0.3 + latent * 25 + rng.normal(0, 8, n), 90, 180)
    diastolic = np.clip(80 + age * 0.15 + latent * 15 + rng.normal(0, 5, n), 60, 120)

    # Heart rate is judged against what the activity explains, so exercise alone is not "risk".
    # The age weight is large enough that, at equal vitals, an older patient never scores lower
    # even though age also raises blood pressure and heart rate here.
    score = (
        0.3 * latent + 0.35 * age / 85 + 0.15 * (hr - 15 * activity - 60) / 90
        + 0.15 * (systolic - 120) / 60 + 0.1 * (98 - spo2) / 8 + rng.normal(0, 0.02, n)
    )

    order_within_patient = pd.Series(patient).groupby(patient).cumcount()
    frame = pd.DataFrame({
        "patient_id": patient,
        "age": age,
        "sex": sex,
        "heart_rate_bpm": hr,
        "spo2_percent": spo2,
        "body_temperature_c": temperature.round(2),
        "systolic_bp_mmhg": systolic,
        "diastolic_bp_mmhg": diastolic,
        "ecg_hr_bpm": ecg_hr,
        "ecg_rr_interval_ms": 60_000 / ecg_hr + rng.normal(0, 5, n),
        "ecg_rmssd_ms": np.clip(rng.normal(np.where(active, 30, 50), np.where(active, 10, 15)), 5, 150),
        "ecg_sdnn_ms": np.clip(rng.normal(np.where(active, 50, 80), np.where(active, 15, 20)), 10, 200),
        "ecg_signal_quality": np.clip(90 - activity * 10 + rng.normal(0, 5, n), 30, 100),
        "activity_level": activity,
        "timestamp": pd.Timestamp("2024-01-01") + pd.to_timedelta(order_within_patient, unit="min"),
        "label": (score > LABEL_CUT).astype(int),
    })

    # Sensor noise added after labelling: spikes and dropouts.
    for row in rng.choice(n, int(n * 0.005), replace=False):
        column = str(rng.choice(["heart_rate_bpm", "systolic_bp_mmhg", "spo2_percent"]))
        frame.loc[row, column] *= rng.uniform(1.15, 1.35)
    frame["spo2_percent"] = frame["spo2_percent"].clip(upper=100)
    for column in ["spo2_percent", "ecg_rmssd_ms", "ecg_sdnn_ms", "ecg_signal_quality"]:
        frame.loc[rng.choice(n, int(n * 0.02), replace=False), column] = np.nan

    return frame.round(2)


def summarize(data: pd.DataFrame) -> dict:
    """Facts about a dataset, including the problems a validation run should catch."""
    per_patient = data.groupby("patient_id").size()
    out_of_range = {
        name: int((~data[name].dropna().between(low, high)).sum())
        for name, (low, high) in VALID_RANGES.items()
    }
    return {
        "rows": len(data),
        "patients": int(data["patient_id"].nunique()),
        "positive_rate": round(float(data["label"].mean()), 4),
        "observations_per_patient": {
            "min": int(per_patient.min()), "mean": round(float(per_patient.mean()), 2),
            "max": int(per_patient.max()),
        },
        "missing": {k: int(v) for k, v in data.isna().sum().items() if v},
        "duplicate_rows": int(data.duplicated().sum()),
        "duplicate_patient_timestamps": int(data.duplicated(["patient_id", "timestamp"]).sum()),
        "range_violations": {k: v for k, v in out_of_range.items() if v},
    }


if __name__ == "__main__":
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.to_csv(DATASET, index=False, date_format="%Y-%m-%dT%H:%M:%S", lineterminator="\n")
    SUMMARY.write_text(json.dumps(summarize(data), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(data):,} rows ({data.label.mean():.1%} positive) to {DATASET}")
