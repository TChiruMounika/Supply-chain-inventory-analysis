import sys
from pathlib import Path

# Make the backend directory importable
BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from services.backorder_service import predict_backorder, THRESHOLD, FEATURES


# Dummy features for testing only (not a real SKU)
sample_features = {feature: 0 for feature in FEATURES}

result = predict_backorder(
    sku_id="TEST_SKU_001",
    warehouse_id="TEST_WH_001",
    features=sample_features
)

print("=" * 50)
print("BACKORDER SERVICE TEST")
print("=" * 50)
print("Model loaded successfully")
print("Threshold:", THRESHOLD)
print("Feature count:", len(FEATURES))
print("Prediction result:")
print(result)
print("=" * 50)