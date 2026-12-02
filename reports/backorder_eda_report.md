# Backorder Prediction – Exploratory Data Analysis (EDA)

## 1. Dataset Overview

- Dataset: `backorder_prediction_dataset.csv`
- Total records: 1,929,935
- Total columns: 24
- Target variable: `BO`
- Missing values: 0
- Exact duplicate rows: 0
- Duplicate SKU values: 0

The dataset contains inventory, demand forecast, sales, supplier and risk-related features for backorder prediction.

## 2. Target Variable Distribution

| BO | Records | Percentage |
|---|---:|---:|
| 0 – Not backordered | 1,915,954 | 99.2756% |
| 1 – Backordered | 13,981 | 0.7244% |

The target variable is highly imbalanced. Accuracy alone is therefore not an appropriate evaluation metric.

Recommended metrics:
- Precision
- Recall
- F1-score
- PR-AUC
- Confusion matrix

Stratified train-test splitting is recommended to preserve the target distribution.

## 3. Feature Overview

The dataset contains 21 model input features, excluding:
- `SKU`: unique identifier.
- `BO`: target variable.
- `source_dataset`: constant metadata column.

The 21 model features are:

`INV, TIM, INQ, FOR3, FOR6, FOR9, SAL1, SAL3, SAL6, SAL9, MIN, RSK1, OVRP, SUP1, SUP2, OVRA, RSK2, RSK3, RSK4, RSK5, RSK6`

`source_dataset` contains only one unique value and is not useful as a predictive feature.

## 4. Data Quality

- Missing cells: 0
- Exact duplicate rows: 0
- Duplicate SKU values: 0
- Duplicate feature patterns excluding SKU and source metadata: 838,332

Different SKUs can have identical feature patterns. These records were not removed because identical feature values do not necessarily indicate duplicate observations.

## 5. Correlation Analysis

The strongest Pearson correlations with the target are:

| Feature | Correlation with BO |
|---|---:|
| INV | -0.120709 |
| FOR3 | 0.114487 |
| FOR6 | 0.109193 |
| FOR9 | 0.099496 |
| SAL1 | 0.074365 |
| SAL3 | 0.072656 |
| SAL6 | 0.055799 |
| OVRA | 0.051627 |
| SAL9 | 0.046501 |
| SUP1 | -0.027404 |

All individual linear correlations are relatively weak (absolute correlation below 0.13).

Inventory has the strongest negative linear correlation with backorders. Forecast and sales features show positive correlations.

Correlation does not establish causation or determine the complete predictive importance of a feature.

Detailed results are stored in `backorder_feature_correlations.csv`.

## 6. Feature Distribution Observations

- `INV` ranges from -1 to 1.
- `TIM` ranges from 0 to 52.
- Forecast and sales features are generally sparse and normalized.
- Several risk features are binary.
- `OVRP` and `OVRA` contain relatively few nonzero observations.

### Negative Inventory Investigation

| Measurement | Count |
|---|---:|
| Negative inventory values | 6,654 |
| Zero inventory values | 123,077 |
| Positive inventory values | 1,800,204 |
| Exactly -1 | 22 |
| Unique negative values | 5,684 |

Negative inventory records by target:

| Target | Records |
|---|---:|
| BO = 0 | 5,617 |
| BO = 1 | 1,037 |

Negative inventory values were retained because their meaning has not yet been established. They should not automatically be replaced with zero.

## 7. Class-wise Feature Observations

The average inventory value is lower for backordered records:

- BO = 0: 0.6370
- BO = 1: 0.0908

Forecast averages are higher for backordered records:

- FOR3: 0.0709 (BO = 0), 0.2534 (BO = 1)
- FOR6: 0.1257 (BO = 0), 0.3698 (BO = 1)
- FOR9: 0.1819 (BO = 0), 0.4774 (BO = 1)

These differences indicate potentially useful predictive patterns.

## 8. Leakage and Dataset Limitations

The accompanying dataset README confirms that the BO labels were preserved and recommends stratified splitting and imbalance-aware evaluation.

However:
- Individual feature definitions are not provided in the README.
-