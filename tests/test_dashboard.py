"""Run every dashboard page against the real API, in process."""

import pytest
import requests
from streamlit.testing.v1 import AppTest


@pytest.fixture
def dashboard(client, monkeypatch):
    def request(method, url, headers=None, timeout=None, **kwargs):
        path = url.removeprefix("http://localhost:8000")
        response = client.request(method, path, headers=headers, **kwargs)

        def raise_for_status():
            if response.status_code >= 400:
                raise requests.HTTPError(response=response)

        response.raise_for_status = raise_for_status
        return response

    monkeypatch.setattr(requests, "request", request)
    return client


def render(page: str) -> AppTest:
    def script(page_name):
        import sys

        sys.path.insert(0, "dashboard")
        import app
        import streamlit as st

        try:
            getattr(app, page_name)()
        except app.ApiError as error:
            st.error(str(error))

    return AppTest.from_function(script, args=(page,), default_timeout=30).run()


@pytest.mark.parametrize("page", ["live_page", "history_page", "what_if_page", "model_page"])
@pytest.mark.parametrize("with_data", [False, True])
def test_page_renders(dashboard, page, with_data):
    if with_data:
        reading = {"device_id": "ESP32_001", "heart_rate_bpm": 140, "spo2_percent": 92}
        assert dashboard.post("/predict", json=reading).status_code == 200
    result = render(page)
    assert not result.exception, result.exception


def test_live_page_flags_a_stale_reading(dashboard):
    reading = {"device_id": "ESP32_001", "heart_rate_bpm": 80, "timestamp": "2026-01-01T00:00:00Z"}
    assert dashboard.post("/predict", json=reading).status_code == 200
    assert any("Not live" in w.value for w in render("live_page").warning)


def test_what_if_without_blood_pressure(dashboard):
    result = render("what_if_page")
    result.toggle[0].set_value(False).run()
    assert not result.exception
    assert any("wearable-only" in i.value for i in result.info)


def test_full_app_starts(dashboard):
    result = AppTest.from_file("../dashboard/app.py", default_timeout=30).run()
    assert not result.exception, result.exception
    assert result.title[0].value == "Live monitor"


@pytest.mark.parametrize("typed", ["..", "../model", "a b"])
def test_typed_device_name_cannot_reach_other_routes(dashboard, typed):
    result = AppTest.from_file("../dashboard/app.py", default_timeout=30)
    result.session_state["device"] = typed
    result.run()
    assert not result.exception, result.exception
    assert any("Device IDs" in e.value for e in result.error)
