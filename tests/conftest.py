import pytest
from fastapi.testclient import TestClient

from server.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API backed by a throwaway database, so tests never touch real data."""
    monkeypatch.setenv("HEART_DB", str(tmp_path / "test.db"))
    monkeypatch.delenv("HEART_API_KEY", raising=False)
    with TestClient(app, base_url="http://localhost") as test_client:
        yield test_client
