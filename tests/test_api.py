from datetime import UTC, datetime, timedelta

import pytest

from heart import ecg
from heart.config import FEATURES, VARIANTS
from server.main import app

READING = {
    "device_id": "dev-1", "heart_rate_bpm": 80, "spo2_percent": 97.5, "body_temperature_c": 36.7,
    "systolic_bp_mmhg": 135, "diastolic_bp_mmhg": 88, "activity_level": 0, "age": 55, "sex": 1,
}
AT_RISK = {**READING, "device_id": "dev-2", "age": 78, "heart_rate_bpm": 112,
           "systolic_bp_mmhg": 172, "diastolic_bp_mmhg": 105, "spo2_percent": 95}


def post(client, **changes):
    response = client.post("/predict", json={**READING, **changes})
    assert response.status_code == 200, response.text
    return response.json()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_and_read_back(client):
    body = post(client)
    assert 0 <= body["risk_score"] <= 1
    assert body["prediction"] == int(body["risk_score"] >= body["threshold"])
    assert body["model_variant"] == "full"
    assert len(body["explanation"]) == len(FEATURES)
    assert body["imputed_features"] == []
    latest = client.get("/latest/dev-1").json()
    assert latest["result"]["risk_score"] == body["risk_score"]
    assert client.get("/stats/dev-1").json()["readings"] == 1
    assert client.get("/devices").json()[0]["device_id"] == "dev-1"


def test_model_separates_obvious_cases(client):
    low = post(client, age=35, heart_rate_bpm=68, systolic_bp_mmhg=124, diastolic_bp_mmhg=84)
    high = client.post("/predict", json=AT_RISK).json()
    assert low["risk_level"] == "low" and not low["alert"]
    assert high["risk_level"] == "high" and high["alert"]


def test_history_covers_the_last_ten_minutes(client):
    lengths = [
        post(client, timestamp=f"2026-01-01T00:{minute:02d}:00Z")["history_length"]
        for minute in (0, 1, 2, 11, 30)
    ]
    assert lengths == [1, 2, 3, 2, 1]


def test_without_blood_pressure_a_crisis_is_still_flagged(client):
    """Regression: median-filled blood pressure used to score every such reading "low"."""
    reading = {"device_id": "wrist", "heart_rate_bpm": 130, "spo2_percent": 89, "age": 75, "sex": 1}
    body = client.post("/predict", json=reading).json()
    assert body["model_variant"] == "wearable"
    assert body["risk_level"] == "high" and body["alert"]
    assert len(body["explanation"]) == len(VARIANTS["wearable"])
    assert not {"systolic_bp_mmhg", "diastolic_bp_mmhg"} & set(body["imputed_features"])


def test_older_reading_ignores_newer_ones(client):
    post(client, timestamp="2026-01-02T00:00:00Z")
    assert post(client, timestamp="2026-01-01T00:00:00Z")["history_length"] == 1


def test_timezones_are_normalised_for_ordering(client):
    post(client, timestamp="2026-01-01T12:00:00+05:30", heart_rate_bpm=70)  # 06:30 UTC
    post(client, timestamp="2026-01-01T08:00:00Z", heart_rate_bpm=90)
    assert client.get("/latest/dev-1").json()["reading"]["heart_rate_bpm"] == 90


def test_profile_is_remembered(client):
    client.put("/devices/dev-1/profile", json={"age": 66, "sex": 0})
    body = {k: v for k, v in READING.items() if k not in ("age", "sex")}
    assert client.post("/predict", json=body).json()["imputed_features"] == []
    assert client.get("/latest/dev-1").json()["reading"]["age"] == 66


def test_missing_vitals_are_reported(client):
    result = client.post("/predict", json={"device_id": "dev-3", "heart_rate_bpm": 75}).json()
    assert {"age", "spo2_percent", "body_temperature_c"} <= set(result["imputed_features"])


@pytest.mark.parametrize("change", [
    {"heart_rate_bpm": 900}, {"spo2_percent": 130}, {"activity_level": 7},
    {"device_id": "a/../b"}, {"device_id": ""}, {"timestamp": "2099-01-01T00:00:00Z"},
    {"heart_rate_bpm": None},
])
def test_rejects_bad_input(client, change):
    assert client.post("/predict", json={**READING, **change}).status_code == 422


def test_rejects_nan(client):
    response = client.post(
        "/predict", content='{"device_id": "d", "heart_rate_bpm": NaN}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_ecg(client):
    samples = ecg.synthetic_ecg(seconds=10, heart_rate=60).tolist()
    measured = client.post("/ecg", json={"samples": samples}).json()
    assert measured["heart_rate_bpm"] == pytest.approx(60, rel=0.03)
    bad = '{"samples": [NaN' + ", 0" * 700 + "]}"
    response = client.post("/ecg", content=bad, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_simulate_without_blood_pressure(client):
    case = {k: v for k, v in AT_RISK.items() if k != "device_id" and "_bp_" not in k}
    assert client.post("/simulate", json=case).json()["model_variant"] == "wearable"


def test_clock_far_ahead_is_rejected(client):
    soon = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    assert client.post("/predict", json={**READING, "timestamp": soon}).status_code == 422


def test_limit_is_bounded(client):
    assert client.get("/readings/dev-1?limit=-1").status_code == 422
    assert client.get("/readings/dev-1?limit=100000").status_code == 422


def test_unknown_device_is_404(client):
    assert client.get("/latest/nobody").status_code == 404


def test_simulate_stores_nothing(client):
    case = {k: v for k, v in AT_RISK.items() if k != "device_id"}
    assert client.post("/simulate", json=case).json()["risk_level"] == "high"
    assert client.get("/devices").json() == []


def test_api_key(client, monkeypatch):
    monkeypatch.setenv("HEART_API_KEY", "test-key")
    assert client.post("/predict", json=READING).status_code == 401
    assert client.get("/devices", headers={"X-API-Key": "nope"}).status_code == 401
    assert client.get("/devices", headers={"X-API-Key": "test-key"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_missing_model_gives_503(client):
    app.state.model = None
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=READING).status_code == 503


@pytest.mark.parametrize("stamp", [
    "0001-01-01T00:00:00Z", "0001-01-01T00:00:00+05:30", "1970-01-01T00:00:05Z",
])
def test_clock_that_was_never_set_is_rejected(client, stamp):
    """Year 1 used to crash with a 500; a 1970 clock piles every reading into one history window."""
    assert client.post("/predict", json={**READING, "timestamp": stamp}).status_code == 422


@pytest.mark.parametrize("device_id", [".", "..", ".hidden"])
def test_device_id_cannot_act_as_a_url_path(client, device_id):
    assert client.post("/predict", json={**READING, "device_id": device_id}).status_code == 422


def test_retried_reading_is_stored_once(client):
    first = post(client, timestamp="2026-01-01T00:00:00Z")
    again = post(client, timestamp="2026-01-01T00:00:00Z")
    assert again == first
    assert client.get("/stats/dev-1").json()["readings"] == 1


def test_different_values_at_the_same_time_are_both_kept(client):
    post(client, timestamp="2026-01-01T00:00:00Z")
    post(client, timestamp="2026-01-01T00:00:00Z", heart_rate_bpm=95)
    assert client.get("/stats/dev-1").json()["readings"] == 2


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8000", "localhost.evil.example", ""])
def test_unknown_hostname_is_rejected(client, host):
    """DNS rebinding: a website points its own domain at this computer to read the data."""
    assert client.get("/devices", headers={"Host": host}).status_code == 400


@pytest.mark.parametrize("host", [
    "localhost:8000", "127.0.0.1:8000", "192.168.1.20:8000", "[::1]:8000", "api:8000",
])
def test_local_names_and_ip_addresses_are_accepted(client, host):
    assert client.get("/devices", headers={"Host": host}).status_code == 200


def test_extra_hostname_can_be_allowed(client, monkeypatch):
    monkeypatch.setenv("HEART_ALLOWED_HOSTS", "monitor.local")
    assert client.get("/devices", headers={"Host": "monitor.local:8000"}).status_code == 200


def test_json_without_a_content_type_is_rejected(client):
    """A website can send this cross-origin without asking; needs fastapi >= 0.132."""
    response = client.post("/predict", content='{"device_id": "d", "heart_rate_bpm": 80}')
    assert response.status_code == 422
    assert client.get("/devices").json() == []
