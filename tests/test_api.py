import pytest
from fastapi.testclient import TestClient

from tests.conftest import CRITICAL_READING, SAFE_READING, WARNING_READING


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info(client):
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert body["labels"] == ["SAFE", "WARNING", "CRITICAL"]
    assert "temperature_c" in body["features"]
    assert 0 <= body["test_metrics"]["macro_f1"] <= 1


@pytest.mark.parametrize(
    "reading, expected",
    [(SAFE_READING, "SAFE"), (WARNING_READING, "WARNING"), (CRITICAL_READING, "CRITICAL")],
)
def test_predict_levels(client, reading, expected):
    r = client.post("/predict", json=reading)
    assert r.status_code == 200
    body = r.json()
    assert body["safety_level"] == expected
    assert body["recommended_action"]


def test_probabilities_sum_to_one(client):
    body = client.post("/predict", json=SAFE_READING).json()
    assert set(body["probabilities"]) == {"SAFE", "WARNING", "CRITICAL"}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert body["confidence"] == max(body["probabilities"].values())


def test_rejects_impossible_voltage(client):
    r = client.post("/predict", json={**SAFE_READING, "voltage_v": 12.0})
    assert r.status_code == 422


def test_rejects_missing_field(client):
    reading = {k: v for k, v in SAFE_READING.items() if k != "gas_ppm"}
    assert client.post("/predict", json=reading).status_code == 422


def test_batch(client):
    readings = [SAFE_READING, SAFE_READING, CRITICAL_READING]
    r = client.post("/predict/batch", json={"readings": readings})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == 3
    assert body["summary"] == {"SAFE": 2, "WARNING": 0, "CRITICAL": 1}


def test_batch_rejects_empty(client):
    assert client.post("/predict/batch", json={"readings": []}).status_code == 422


def test_returns_503_without_model(client, monkeypatch, tmp_path):
    from app.main import app, state

    loaded = state["model"]
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    try:
        with TestClient(app) as c:
            assert c.get("/health").json()["model_loaded"] is False
            assert c.post("/predict", json=SAFE_READING).status_code == 503
    finally:
        state["model"] = loaded  # give the shared test client its model back
