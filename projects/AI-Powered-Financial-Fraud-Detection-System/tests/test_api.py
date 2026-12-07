import pytest
import numpy as np

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

import api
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


@pytest.fixture
def loaded_client(tmp_path, monkeypatch):
    class CountModel:
        def predict_proba(self, features):
            if 999 in features["amount"].values:
                raise ValueError("deterministic test inference failure")
            probability = features["dest_popularity"].to_numpy() / 10
            return np.column_stack((1 - probability, probability))

    (tmp_path / "metadata.json").touch()
    feature_state = {
        "amount_95": 50, "amount_99": 100, "user_avg_amount": {"C0": 10},
        "last_amount": {"C0": 10}, "user_tx_count": {"C0": 1},
        "user_last_step": {"C0": 10}, "dest_popularity": {"C2": 1},
    }
    models = dict.fromkeys(("xgb", "lgb", "cat"), CountModel())
    metadata = {"feature_state": feature_state, "test_metrics": {"threshold": 0.5}}
    monkeypatch.setattr(api, "load_artifacts", lambda _: (models, metadata))
    with TestClient(create_app(tmp_path)) as client:
        yield client


def transaction(step, amount=100, origin="C1"):
    return {
        "step": step, "type": "TRANSFER", "amount": amount,
        "nameOrig": origin, "nameDest": "C2", "oldbalanceOrg": 100,
        "oldbalanceDest": 0,
    }


def test_stale_single_and_batch_do_not_pollute_shared_history(loaded_client):
    client = loaded_client
    assert client.post("/v1/score", json=transaction(9)).status_code == 409
    assert client.post("/v1/score", json=transaction(20)).json()["probability"] == pytest.approx(0.1)
    assert client.post("/v1/score", json=transaction(19, origin="C3")).status_code == 409
    stale = client.post("/v1/score:batch", json={"transactions": [transaction(21), transaction(19)]})
    assert stale.status_code == 409
    ordered = client.post("/v1/score:batch", json={"transactions": [transaction(22), transaction(20)]})
    assert ordered.status_code == 200
    assert [p["probability"] for p in ordered.json()["predictions"]] == pytest.approx([0.3, 0.2])
    assert client.post("/v1/score", json=transaction(21)).status_code == 409


def test_failed_inference_does_not_advance_step_or_update_history(loaded_client):
    client = loaded_client
    assert client.post("/v1/score", json=transaction(20, amount=999)).status_code == 422
    response = client.post("/v1/score", json=transaction(11))
    assert response.status_code == 200
    assert response.json()["probability"] == pytest.approx(0.1)
