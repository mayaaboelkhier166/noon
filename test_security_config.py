from fastapi.testclient import TestClient

from api.main import app


def test_admin_routes_require_api_key(monkeypatch):
    monkeypatch.setenv("PRELOAD_ENGINE", "false")
    monkeypatch.setenv("API_KEYS", "admin-secret")

    client = TestClient(app)

    missing_key = client.get("/chunks")
    assert missing_key.status_code == 401

    valid_key = client.get("/chunks", headers={"X-API-Key": "admin-secret"})
    assert valid_key.status_code == 200


def test_admin_routes_fail_closed_without_config(monkeypatch):
    monkeypatch.setenv("PRELOAD_ENGINE", "false")
    monkeypatch.delenv("API_KEYS", raising=False)

    client = TestClient(app)

    response = client.get("/chunks")
    assert response.status_code == 503


def test_public_reads_can_be_gated(monkeypatch):
    monkeypatch.setenv("PRELOAD_ENGINE", "false")
    monkeypatch.setenv("REQUIRE_API_KEY_FOR_READS", "true")
    monkeypatch.setenv("API_KEYS", "read-secret")

    client = TestClient(app)

    missing_key = client.get("/sections")
    assert missing_key.status_code == 401

    valid_key = client.get("/sections", headers={"X-API-Key": "read-secret"})
    assert valid_key.status_code == 200


def test_gated_reads_fail_closed_without_config(monkeypatch):
    monkeypatch.setenv("PRELOAD_ENGINE", "false")
    monkeypatch.setenv("REQUIRE_API_KEY_FOR_READS", "true")
    monkeypatch.delenv("API_KEYS", raising=False)

    client = TestClient(app)

    response = client.get("/sections")
    assert response.status_code == 503
