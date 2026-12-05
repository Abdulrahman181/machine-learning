import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from api import create_app


def test_health_and_not_ready_without_artifacts(tmp_path):
    with TestClient(create_app(tmp_path / "missing")) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").json()["status"] == "not_ready"
        assert client.get("/v1/metadata").json()["artifact_loaded"] is False


def test_score_requires_loaded_artifact(tmp_path):
    payload = {
        "step": 1,
        "type": "TRANSFER",
        "amount": 100.0,
        "nameOrig": "C1",
        "nameDest": "C2",
        "oldbalanceOrg": 100.0,
        "oldbalanceDest": 0.0,
    }
    with TestClient(create_app(tmp_path / "missing")) as client:
        response = client.post("/v1/score", json=payload)
        assert response.status_code == 503


def test_request_schema_rejects_invalid_amount(tmp_path):
    payload = {
        "step": 1,
        "type": "TRANSFER",
        "amount": -1,
        "nameOrig": "C1",
        "nameDest": "C2",
        "oldbalanceOrg": 100.0,
        "oldbalanceDest": 0.0,
    }
    with TestClient(create_app(tmp_path / "missing")) as client:
        response = client.post("/v1/score", json=payload)
        assert response.status_code == 422
