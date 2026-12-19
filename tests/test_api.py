"""Integration tests for FastAPI serving endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from stock_analytics.api import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"


def test_indicators_predict_drift_and_agent_endpoints() -> None:
    ind_resp = client.get("/market/LOCAL/indicators?prefer_live=false")
    assert ind_resp.status_code == 200
    assert ind_resp.json()["symbol"] == "LOCAL"

    pred_resp = client.post(
        "/predict",
        json={"symbol": "LOCAL", "horizon_days": 7, "confidence_level": 0.9, "prefer_live": False},
    )
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert len(pred_data["forecasts"]) == 7
    assert len(pred_data["top_shap_drivers"]) > 0

    drift_resp = client.get("/drift/LOCAL?prefer_live=false")
    assert drift_resp.status_code == 200
    assert drift_resp.json()["total_features_checked"] >= 15

    agent_resp = client.post(
        "/agent/analyze",
        json={
            "symbol": "LOCAL",
            "question": "Summarize outlook and risk",
            "horizon_days": 7,
            "prefer_live": False,
        },
    )
    assert agent_resp.status_code == 200
    agent_data = agent_resp.json()
    assert len(agent_data["tool_traces"]) == 4
