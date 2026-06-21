from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_ok():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "grounded"
    assert body["role_gate_enabled"] is True


def test_ready_reports_state():
    response = client.get("/ready")
    assert response.status_code == 200
    assert "ingested" in response.json()


def test_ask_before_ingest_returns_409():
    response = client.post(
        "/ask",
        json={"question": "what is fastapi?", "top_k": 3, "user_role": "public"},
    )
    assert response.status_code == 409
