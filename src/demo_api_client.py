"""
Task 4: API Client Demonstration
Demonstrates two valid predictions and one invalid request using httpx.
Run this script with the API server already running:
    uvicorn src.api:app --host 0.0.0.0 --port 8000
Or use the FastAPI TestClient (no server needed) by passing --no-server.
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def demo_with_test_client():
    """In-process demo using FastAPI TestClient (no running server needed)."""
    # Ensure src is on path for the TestClient to find the api module
    src_path = str(Path(__file__).parent)
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

    from fastapi.testclient import TestClient
    from api import app, load_artefacts

    # Manually trigger startup since TestClient context manager handles lifespan
    with TestClient(app) as client:
        run_demo(client, via="FastAPI TestClient (in-process)")


def demo_with_live_server(base_url: str):
    """Demo against a running server using httpx."""
    import httpx
    client = httpx.Client(base_url=base_url, timeout=30)
    run_demo(client, via=f"httpx → {base_url}")


def run_demo(client, via: str):
    separator = "=" * 65

    print(f"\n{separator}")
    print(f"Microgrid Peak Demand API Demo  [{via}]")
    print(separator)

    # ----------------------------------------------------------------
    # Health check
    # ----------------------------------------------------------------
    print("\n1. Health Check")
    r = client.get("/health")
    body = r.json()
    print(f"   GET /health → HTTP {r.status_code}")
    print(f"   Response: {json.dumps(body, indent=4)}")
    assert r.status_code == 200 and body["status"] == "ok"

    # ----------------------------------------------------------------
    # Valid prediction 1 – High-demand working day
    # ----------------------------------------------------------------
    print("\n2. Valid Prediction 1: High-demand working day")
    payload_1 = {
        "record_id":               "demo_001",
        "building_occupancy":      92.0,
        "laboratory_utilization":  85.0,
        "ambient_temperature":     40.0,
        "ac_utilization":          95.0,
        "server_load":             88.0,
        "expected_solar_output":   30.0,
        "battery_discharge_plan":  5.0,
        "working_day":             1,
    }
    r = client.post("/predict", json=payload_1)
    body = r.json()
    print(f"   POST /predict → HTTP {r.status_code}")
    print(f"   Input:    occupancy={payload_1['building_occupancy']}%  "
          f"ac={payload_1['ac_utilization']}%  "
          f"temp={payload_1['ambient_temperature']}°C  "
          f"solar={payload_1['expected_solar_output']}kW")
    print(f"   Response: {json.dumps(body, indent=4)}")
    assert r.status_code == 200
    print(f"   ✓ Predicted peak demand: {body['predicted_peak_demand_kw']:.2f} kW")

    # ----------------------------------------------------------------
    # Valid prediction 2 – Low-demand weekend with heavy solar
    # ----------------------------------------------------------------
    print("\n3. Valid Prediction 2: Low-demand weekend with heavy solar")
    payload_2 = {
        "record_id":               "demo_002",
        "building_occupancy":      18.0,
        "laboratory_utilization":  5.0,
        "ambient_temperature":     21.0,
        "ac_utilization":          10.0,
        "server_load":             25.0,
        "expected_solar_output":   185.0,
        "battery_discharge_plan":  60.0,
        "working_day":             0,
    }
    r = client.post("/predict", json=payload_2)
    body = r.json()
    print(f"   POST /predict → HTTP {r.status_code}")
    print(f"   Input:    occupancy={payload_2['building_occupancy']}%  "
          f"ac={payload_2['ac_utilization']}%  "
          f"temp={payload_2['ambient_temperature']}°C  "
          f"solar={payload_2['expected_solar_output']}kW")
    print(f"   Response: {json.dumps(body, indent=4)}")
    assert r.status_code == 200
    print(f"   ✓ Predicted peak demand: {body['predicted_peak_demand_kw']:.2f} kW")

    # ----------------------------------------------------------------
    # Invalid request – ac_utilization > 100 and battery < 0
    # ----------------------------------------------------------------
    print("\n4. Invalid Request: ac_utilization=150% and battery_discharge=-10kW")
    payload_bad = {
        "record_id":               "demo_bad",
        "building_occupancy":      75.0,
        "laboratory_utilization":  60.0,
        "ambient_temperature":     32.5,
        "ac_utilization":          150.0,     # INVALID: > 100%
        "server_load":             65.0,
        "expected_solar_output":   90.0,
        "battery_discharge_plan":  -10.0,     # INVALID: negative
        "working_day":             1,
    }
    r = client.post("/predict", json=payload_bad)
    body = r.json()
    print(f"   POST /predict → HTTP {r.status_code}  (expected 422)")
    errors = [
        f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}"
        for e in body.get("detail", [])
    ]
    print(f"   Validation errors:")
    for err in errors:
        print(f"     - {err}")
    assert r.status_code == 422
    print("   ✓ Request correctly rejected with 422 Unprocessable Entity")

    print(f"\n{separator}")
    print("All demo assertions passed.")
    print(separator)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-server",
        action="store_true",
        help="Use in-process TestClient instead of a live server",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000",
                        help="Base URL of a running API server")
    args = parser.parse_args()

    if args.no_server:
        demo_with_test_client()
    else:
        try:
            import httpx
            httpx.get(args.url + "/health", timeout=2)
            demo_with_live_server(args.url)
        except Exception:
            print("Live server not reachable – falling back to TestClient")
            demo_with_test_client()
