"""
Task 4: API Tests
Tests:
  - Two valid prediction requests
  - One invalid request (utilization > 100 and negative battery discharge)
Uses httpx (async-capable HTTP client) – no Swagger UI.
"""

import sys
import json
import pytest
import httpx
from pathlib import Path

# ---------------------------------------------------------------------------
# If the API is not running, fall back to TestClient
# ---------------------------------------------------------------------------
try:
    from fastapi.testclient import TestClient
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from api import app
    _USE_TEST_CLIENT = True
except Exception:
    _USE_TEST_CLIENT = False

BASE_URL = "http://127.0.0.1:8000"

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    if _USE_TEST_CLIENT:
        # Use in-process test client (no server needed)
        with TestClient(app) as c:
            yield c
    else:
        yield httpx.Client(base_url=BASE_URL, timeout=30)


# ---------------------------------------------------------------------------
# Valid payload 1: Normal working day, moderate load
# ---------------------------------------------------------------------------
VALID_PAYLOAD_1 = {
    "record_id":               "test_valid_001",
    "building_occupancy":      75.0,
    "laboratory_utilization":  60.0,
    "ambient_temperature":     32.5,
    "ac_utilization":          80.0,
    "server_load":             65.0,
    "expected_solar_output":   90.0,
    "battery_discharge_plan":  20.0,
    "working_day":             1,
}

# Valid payload 2: Weekend, low occupancy, strong solar
VALID_PAYLOAD_2 = {
    "record_id":               "test_valid_002",
    "building_occupancy":      20.0,
    "laboratory_utilization":  10.0,
    "ambient_temperature":     22.0,
    "ac_utilization":          15.0,
    "server_load":             30.0,
    "expected_solar_output":   180.0,
    "battery_discharge_plan":  50.0,
    "working_day":             0,
}

# Invalid payload: ac_utilization > 100 and battery_discharge_plan < 0
INVALID_PAYLOAD = {
    "record_id":               "test_invalid_001",
    "building_occupancy":      75.0,
    "laboratory_utilization":  60.0,
    "ambient_temperature":     32.5,
    "ac_utilization":          150.0,   # INVALID: > 100
    "server_load":             65.0,
    "expected_solar_output":   90.0,
    "battery_discharge_plan":  -10.0,   # INVALID: negative
    "working_day":             1,
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestHealth:
    def test_health_endpoint_returns_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200, f"Health check failed: {response.text}"
        body = response.json()
        assert body["status"] == "ok"
        assert "model_name" in body
        print(f"\n[HEALTH] status={body['status']}  model={body['model_name']}")


class TestValidPredictions:
    def test_valid_prediction_1(self, client):
        """Normal working day – should return a positive kW value."""
        response = client.post("/predict", json=VALID_PAYLOAD_1)
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )
        body = response.json()
        assert "predicted_peak_demand_kw" in body
        demand = body["predicted_peak_demand_kw"]
        assert demand >= 10.0, f"Demand {demand} kW is below the floor of 10 kW"
        print(f"\n[VALID 1] record_id={body['record_id']}  "
              f"predicted={demand:.2f} kW  model={body['model_name']}")

    def test_valid_prediction_2(self, client):
        """Weekend with strong solar – should return a lower demand value."""
        response = client.post("/predict", json=VALID_PAYLOAD_2)
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )
        body = response.json()
        demand = body["predicted_peak_demand_kw"]
        assert demand >= 10.0, f"Demand {demand} kW is below the floor of 10 kW"
        print(f"\n[VALID 2] record_id={body['record_id']}  "
              f"predicted={demand:.2f} kW  model={body['model_name']}")

    def test_valid_prediction_2_lower_than_1(self, client):
        """
        Low-occupancy weekend with heavy solar should predict less demand
        than a high-occupancy working day with moderate solar.
        """
        r1 = client.post("/predict", json=VALID_PAYLOAD_1).json()
        r2 = client.post("/predict", json=VALID_PAYLOAD_2).json()
        d1 = r1["predicted_peak_demand_kw"]
        d2 = r2["predicted_peak_demand_kw"]
        assert d2 < d1, (
            f"Expected weekend low-load ({d2:.2f}) < working-day high-load ({d1:.2f})"
        )
        print(f"\n[ORDER CHECK] weekend={d2:.2f} kW < workday={d1:.2f} kW ✓")


class TestInvalidPrediction:
    def test_invalid_ac_and_battery(self, client):
        """
        ac_utilization=150 (>100) and battery_discharge_plan=-10 (<0)
        must be rejected with HTTP 422 Unprocessable Entity.
        """
        response = client.post("/predict", json=INVALID_PAYLOAD)
        assert response.status_code == 422, (
            f"Expected 422 for invalid inputs, got {response.status_code}: {response.text}"
        )
        body = response.json()
        # FastAPI/Pydantic returns a 'detail' list of validation errors
        assert "detail" in body
        error_locs = [
            tuple(e["loc"]) for e in body["detail"]
        ]
        print(f"\n[INVALID] HTTP {response.status_code} – validation errors at: {error_locs}")

    def test_invalid_utilization_above_100(self, client):
        """laboratory_utilization > 100 must be rejected."""
        payload = VALID_PAYLOAD_1.copy()
        payload["laboratory_utilization"] = 110.0
        response = client.post("/predict", json=payload)
        assert response.status_code == 422, (
            f"Expected 422, got {response.status_code}"
        )

    def test_negative_battery_discharge(self, client):
        """Negative battery_discharge_plan must be rejected."""
        payload = VALID_PAYLOAD_1.copy()
        payload["battery_discharge_plan"] = -5.0
        response = client.post("/predict", json=payload)
        assert response.status_code == 422, (
            f"Expected 422, got {response.status_code}"
        )
