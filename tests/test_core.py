import numpy as np
import pandas as pd
import pytest

from heart import config, ecg
from heart.alerts import vital_alerts
from heart.data import generate
from heart.features import add_history, build_row, window_start
from heart.model import RiskModel
from heart.store import Store
from heart.train import threshold_for_recall, train


@pytest.fixture(scope="module")
def data():
    return generate(n_rows=3_000, n_patients=150)


def test_demographics_are_fixed_per_patient(data):
    assert data.groupby("patient_id")[["age", "sex"]].nunique().max().max() == 1


def test_generator_is_reproducible(data):
    pd.testing.assert_frame_equal(data, generate(n_rows=3_000, n_patients=150))


def test_values_are_within_accepted_ranges(data):
    for name, (low, high) in config.VALID_RANGES.items():
        assert data[name].dropna().between(low, high).all(), name


def test_serving_features_match_training_features(data, tmp_path):
    """The API builds rows one at a time from stored readings; they must equal the training matrix."""
    one = data[data.patient_id == data.patient_id.iloc[0]].copy()
    # Uneven gaps, some longer than the window, so the time cut-off is actually exercised.
    gaps = np.resize([1, 3, 0.5, 12, 2, 1, 1, 7], len(one))
    one["timestamp"] = pd.Timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(np.cumsum(gaps), unit="min")
    patient = add_history(one)

    store = Store(tmp_path / "parity.db")
    served = []
    for row in patient.to_dict("records"):
        reading = {k: (None if pd.isna(row[k]) else row[k])
                   for k in config.DEMOGRAPHICS + config.VITALS}
        moment = row["timestamp"].to_pydatetime()
        since = window_start(moment).isoformat(timespec="microseconds")
        now = moment.isoformat(timespec="microseconds")
        served.append(build_row(reading, store.earlier("d", since, now)))
        store.save("d", now, reading, {"risk_score": 0.0, "prediction": 0, "alert": False})
    pd.testing.assert_frame_equal(
        pd.concat(served, ignore_index=True), patient[config.FEATURES].astype(float)
    )


def test_history_is_a_span_of_time_not_a_count():
    stamps = pd.to_datetime(["2024-01-01T00:00:00", "2024-01-01T00:00:05", "2024-01-01T00:20:00"])
    frame = pd.DataFrame({"patient_id": 1, "timestamp": stamps,
                          **{n: [60.0, 80.0, 100.0] for n in config.HISTORY_SOURCES}})
    assert add_history(frame)["heart_rate_bpm_avg"].tolist() == [60.0, 70.0, 100.0]


def test_history_never_looks_ahead(data):
    full = add_history(data)
    prefix = add_history(data.groupby("patient_id").head(3))
    pd.testing.assert_frame_equal(
        full.groupby("patient_id").head(3).reset_index(drop=True)[config.HISTORY_FEATURES],
        prefix[config.HISTORY_FEATURES],
    )


def test_threshold_reaches_target_recall():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 500), rng.random(500)
    assert (p[y == 1] >= threshold_for_recall(y, p, 0.9)).mean() >= 0.9


def test_classes_are_balanced():
    """The project plan asks for roughly 45-55% in each class."""
    assert 0.45 <= generate()["label"].mean() <= 0.55


def test_exercise_alone_does_not_raise_the_label_or_score():
    model = RiskModel()
    reading = {"age": 60, "sex": 1, "heart_rate_bpm": 110, "spo2_percent": 97}
    resting = model.score({**reading, "activity_level": 0}, [])["risk_score"]
    exercising = model.score({**reading, "activity_level": 3}, [])["risk_score"]
    assert exercising < resting


def test_training_runs_end_to_end(data):
    models, metadata = train(data, rounds=20, names=["Logistic Regression"])
    assert set(models) == set(metadata["variants"]) == {"full", "wearable"}
    assert metadata["variants"]["full"]["test"]["roc_auc"] > 0.9
    assert metadata["variants"]["wearable"]["test"]["roc_auc"] > 0.85


@pytest.mark.parametrize("variant, pressure", [
    ("full", {"systolic_bp_mmhg": 150, "diastolic_bp_mmhg": 95}), ("wearable", {}),
])
def test_explanation_adds_up_to_the_score(variant, pressure):
    """Score minus the summed contributions must be the same baseline for any input."""
    model = RiskModel()
    in_probability_space = model.metadata["variants"][variant]["model"] == "Random Forest"

    def baseline(**reading):
        result = model.score({**pressure, **reading}, [])
        assert result["model_variant"] == variant
        p = result["risk_score"]
        output = p if in_probability_space else np.log(p / (1 - p))
        return output - sum(c["contribution"] for c in result["explanation"])

    assert baseline(age=60, sex=1, heart_rate_bpm=90) == pytest.approx(
        baseline(age=50, sex=0, heart_rate_bpm=80), abs=0.01
    )


@pytest.mark.parametrize("variant", ["full", "wearable"])
@pytest.mark.parametrize("vital, direction", [
    ("age", 1), ("heart_rate_bpm", 1), ("systolic_bp_mmhg", 1),
    ("diastolic_bp_mmhg", 1), ("spo2_percent", -1),
])
def test_worse_vitals_never_lower_the_risk(variant, vital, direction):
    """Guards against sign errors in the data generator, the features or the model."""
    if variant == "wearable" and vital in config.BLOOD_PRESSURE:
        pytest.skip("the wearable model has no blood pressure input")
    model = RiskModel()
    base = {"age": 55, "sex": 1, "heart_rate_bpm": 92, "spo2_percent": 96, "body_temperature_c": 36.7,
            "activity_level": 0}
    if variant == "full":
        base |= {"systolic_bp_mmhg": 142, "diastolic_bp_mmhg": 92}
    low, high = config.VALID_RANGES[vital]
    values = np.linspace(low, high, 25)
    # Move the whole history window together with the current reading.
    scores = [model.score({**base, vital: v}, [{**base, vital: v}] * 3)["risk_score"] for v in values]
    steps = np.diff(scores) * direction
    assert steps.min() >= -1e-6
    assert steps.sum() > 0


@pytest.mark.parametrize("heart_rate", [45, 75, 120, 180])
def test_ecg_heart_rate(heart_rate):
    measured = ecg.analyse(ecg.synthetic_ecg(seconds=20, heart_rate=heart_rate, noise=0.1))
    assert measured["heart_rate_bpm"] == pytest.approx(heart_rate, rel=0.03)
    assert measured["signal_quality"] > 90


@pytest.mark.parametrize("seed", range(5))
def test_ecg_reports_no_heart_rate_for_noise(seed):
    """A detached electrode must not turn into a confident heart rate."""
    noise = np.random.default_rng(seed).normal(0, 1, 2000)
    assert ecg.analyse(noise)["heart_rate_bpm"] is None


def test_ecg_flat_line_and_short_input():
    assert ecg.analyse(np.zeros(1000))["heart_rate_bpm"] is None
    with pytest.raises(ValueError):
        ecg.analyse(np.zeros(100))


def test_alerts():
    assert vital_alerts({"heart_rate_bpm": 75, "spo2_percent": 98}) == []
    assert vital_alerts({"heart_rate_bpm": 135, "activity_level": 3}) == []
    assert vital_alerts({"heart_rate_bpm": 135, "activity_level": 0})
    assert vital_alerts({"spo2_percent": 85})[0]["severity"] == "critical"
