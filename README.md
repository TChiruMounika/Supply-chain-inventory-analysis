
# Member 3 – Backorder Prediction Module

## 1. Overview

Developed a machine learning module to predict potential inventory backorders using historical inventory and supply-chain features.

The module includes:
- Exploratory Data Analysis (EDA)
- Class imbalance analysis
- Comparison of Logistic Regression, Random Forest, XGBoost and CatBoost
- CatBoost prediction backend
- Threshold-based risk classification
- SHAP-based prediction explanations
- FastAPI integration
- Input validation and automated tests

## 2. Dataset

- Total records: 1,929,935
- Total columns: 24
- Target: BO
- Target classes: 0 (No Backorder), 1 (Backorder)
- Backorder records: 13,981
- Class imbalance: approximately 137:1

The original dataset is not included in this module package.

## 3. Model Comparison

Exploratory benchmark results at threshold 0.5:

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.0744 | 0.9137 | 0.0268 | 0.9052 | 0.0521 |
| Random Forest | 0.1766 | 0.9510 | 0.0716 | 0.8319 | 0.1318 |
| XGBoost | 0.2016 | 0.9534 | 0.0568 | 0.8809 | 0.1067 |
| CatBoost | 0.1890 | 0.9513 | 0.0582 | 0.8770 | 0.1091 |

The existing production backend uses a separately trained CatBoost model and its optimized threshold. These benchmark metrics should not be treated as directly comparable to the production model metrics.

## 4. Production Backend Model

Model: CatBoost

Decision threshold: 0.900343

Existing evaluation metrics:
- Precision: 0.1933
- Recall: 0.5215
- F1-score: 0.2821
- PR-AUC: 0.2206
- ROC-AUC: 0.9544

## 5. API Integration

Endpoint:

POST /api/backorder/predict

Request structure:

{
  "sku_id": "SKU-1001",
  "warehouse_id": "WH-01",
  "features": {
    "INV": 10,
    "TIM": 5,
    "INQ": 20,
    "FOR3": 10,
    "FOR6": 15,
    "FOR9": 20,
    "SAL1": 5,
    "SAL3": 10,
    "SAL6": 15,
    "SAL9": 20,
    "MIN": 5,
    "RSK1": 0,
    "OVRP": 0,
    "SUP1": 10,
    "SUP2": 15,
    "OVRA": 0,
    "RSK2": 0,
    "RSK3": 0,
    "RSK4": 0,
    "RSK5": 0,
    "RSK6": 0
  }
}

The values above are illustrative only. Replace them with actual inventory data.

All 21 features are mandatory. Missing, unexpected, non-numeric or non-finite values are rejected.

Response includes:
- Backorder prediction
- Backorder probability
- Risk level
- Decision threshold
- Top five SHAP contribution factors

## 6. Risk Classification

- HIGH: probability >= decision threshold
- MEDIUM: probability >= 0.50 and below decision threshold
- LOW: probability < 0.50

## 7. Run Locally

From the repository root:

1. Create and activate a virtual environment.
2. Install dependencies:

   pip install -r backend/requirements-backorder.txt

3. Start the FastAPI application using the repository's configured entry point.
4. Open:

   http://127.0.0.1:8000/docs

Confirm the application entry point and port before running if they differ from this address.

## 8. Testing

Run:

   python -m pytest backend/tests/test_backorder.py -v

Latest verification: 6 tests passed.

## 9. Deliverables

- CatBoost production model and threshold
- Model benchmark artifacts
- Model comparison CSV
- Prediction probability CSV
- EDA report and visualizations
- Confusion matrices
- Precision-recall comparison chart
- SHAP feature-importance chart
- FastAPI backend and tests
