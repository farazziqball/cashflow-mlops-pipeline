from fastapi.testclient import TestClient
from api.main import app


client = TestClient(app)


def test_health_endpoint() -> None:
    """Verify /health returns HTTP 200 and a status field."""
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert "status" in body


def test_predict_endpoint_when_model_exists() -> None:
    """Verify /predict returns a numeric prediction if model artifact exists."""
    health_body = client.get("/health").json()
    if health_body.get("status") != "healthy":
        return

    payload = {
        "prev_1d_net_cashflow": 2500.0,
        "prev_1d_inflow_amount": 10000.0,
        "prev_1d_outflow_amount": 7500.0,
        "rolling_3d_net_cashflow": 1800.0,
        "rolling_3d_outflow_amount": 8200.0,
        "day_of_week": 3,
        "sim_age_days": 540.0,
        "market_interest_rate_pct": 14.2,
        "market_inflation_rate_pct": 9.1,
        "market_activity_index": 102.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    result = response.json()
    assert "predicted_next_day_cashflow" in result
    assert isinstance(result["predicted_next_day_cashflow"], float)