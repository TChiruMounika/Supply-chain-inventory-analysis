
import sys
from pathlib import Path
import json
from fastapi.testclient import TestClient

# Add backend directory to import path
BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from main import app
from services.backorder_service import FEATURES

client = TestClient(app)


def create_valid_payload():
    return {
        "sku_id": "TEST_SKU_001",
        "warehouse_id": "WH_001",
        "features": {feature: 0 for feature in FEATURES}
    }


def test_valid_prediction():
    response = client.post(
        "/api/backorder/predict",
        json=create_valid_payload()
    )

    assert response.status_code == 200



    result = response.json()

    assert result["sku_id"] == "TEST_SKU_001"
    assert result["warehouse_id"] == "WH_001"
    assert result["backorder_prediction"] in [0, 1]
    assert 0 <= result["backorder_probability"] <= 1
    assert result["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert len(result["top_factors"]) == 5


def test_missing_feature_returns_422():
    payload = create_valid_payload()
    payload["features"].pop("RSK6")

    response = client.post(
        "/api/backorder/predict",
        json=payload
    )

    assert response.status_code == 422
    assert "RSK6" in response.json()["detail"]["missing_features"]


def test_non_numeric_feature_returns_422():
    payload = create_valid_payload()
    payload["features"]["INV"] = "invalid"

    response = client.post(
        "/api/backorder/predict",
        json=payload
    )

    assert response.status_code == 422


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_unexpected_feature_returns_422():
    payload = create_valid_payload()
    payload["features"]["UNKNOWN_FEATURE"] = 123

    response = client.post(
        "/api/backorder/predict",
        json=payload
    )

    assert response.status_code == 422
    assert "UNKNOWN_FEATURE" in response.json()["detail"]
    
def test_infinite_feature_returns_422():
    payload = create_valid_payload()
    payload["features"]["INV"] = float("inf")

    response = client.post(
        "/api/backorder/predict",
        content=json.dumps(payload, allow_nan=True),
        headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422