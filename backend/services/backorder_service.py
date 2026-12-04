
from pathlib import Path
import json
import math

import pandas as pd
from catboost import CatBoostClassifier, Pool


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "backorder"

MODEL_PATH = MODEL_DIR / "catboost_backorder_model.cbm"
THRESHOLD_PATH = MODEL_DIR / "backorder_threshold.json"


# --------------------------------------------------
# Model features (must match training feature order)
# --------------------------------------------------

FEATURES = [
    "INV", "TIM", "INQ", "FOR3", "FOR6", "FOR9",
    "SAL1", "SAL3", "SAL6", "SAL9", "MIN", "RSK1",
    "OVRP", "SUP1", "SUP2", "OVRA", "RSK2", "RSK3",
    "RSK4", "RSK5", "RSK6"
]


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

model = CatBoostClassifier()
model.load_model(str(MODEL_PATH))


# --------------------------------------------------
# Load optimized decision threshold
# --------------------------------------------------

with open(THRESHOLD_PATH, "r") as file:
    threshold_data = json.load(file)

if "threshold" not in threshold_data:
    raise ValueError("Threshold key missing from backorder_threshold.json")

THRESHOLD = float(threshold_data["threshold"])

if not 0 <= THRESHOLD <= 1:
    raise ValueError("Threshold must be between 0 and 1")


# --------------------------------------------------
# Prediction service
# --------------------------------------------------

def predict_backorder(
    sku_id: str,
    warehouse_id: str,
    features: dict
) -> dict:

    # Validate missing features
    missing = [f for f in FEATURES if f not in features]

    if missing:
        raise ValueError(f"Missing required features: {missing}")

    # Validate unexpected features
    unexpected = [f for f in features if f not in FEATURES]

    if unexpected:
        raise ValueError(f"Unexpected features received: {unexpected}")

    # Validate finite numerical values
    invalid_values = [
    feature for feature in FEATURES
    if not math.isfinite(float(features[feature]))
]

    if invalid_values:
     raise ValueError(
        f"Features must contain finite numeric values: {invalid_values}"
    )

    # Keep exact training feature order
    input_df = pd.DataFrame(
        [[features[f] for f in FEATURES]],
        columns=FEATURES
    )

    # Predict probability
    probability = float(model.predict_proba(input_df)[0][1])

    # Apply trained decision threshold
    prediction = int(probability >= THRESHOLD)

    # Risk level
    if probability >= THRESHOLD:
        risk_level = "HIGH"
    elif probability >= 0.50:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    # CatBoost native SHAP contributions
    shap_pool = Pool(input_df)
    shap_values = model.get_feature_importance(
        data=shap_pool,
        type="ShapValues"
    )

    contributions = shap_values[0][:-1]

    # Build feature explanations
    explanation = []

    for feature, value, contribution in zip(
        FEATURES,
        input_df.iloc[0].tolist(),
        contributions
    ):
        explanation.append({
            "feature": feature,
            "feature_value": float(value),
            "shap_contribution": float(contribution)
        })

    # Rank by contribution magnitude
    explanation.sort(
        key=lambda item: abs(item["shap_contribution"]),
        reverse=True
    )

    # Return prediction response
    return {
        "sku_id": sku_id,
        "warehouse_id": warehouse_id,
        "backorder_prediction": prediction,
        "backorder_probability": round(probability, 6),
        "risk_level": risk_level,
        "decision_threshold": THRESHOLD,
        "top_factors": explanation[:5],
        "explanation_type": "CatBoost SHAP contributions (raw model score)"
    }