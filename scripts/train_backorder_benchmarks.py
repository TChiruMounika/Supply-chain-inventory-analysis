
"""
Member 3 - Backorder Prediction Model Benchmark
Models: Logistic Regression, Random Forest, XGBoost, CatBoost

Uses one common stratified train/test split.
Does not overwrite the existing production CatBoost model.
"""

import gc
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = Path(
    r"C:\Users\shiva\Downloads\ai ida project"
    r"\supply_chain_fully_complete_ml_datasets"
    r"\backorder_prediction_dataset.csv"
)

RESULT_DIR = ROOT / "results" / "backorder"
MODEL_DIR = ROOT / "models" / "backorder" / "benchmarks"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURES = [
    "INV", "TIM", "INQ", "FOR3", "FOR6", "FOR9",
    "SAL1", "SAL3", "SAL6", "SAL9", "MIN",
    "RSK1", "OVRP", "SUP1", "SUP2", "OVRA",
    "RSK2", "RSK3", "RSK4", "RSK5", "RSK6"
]

TARGET = "BO"

# --------------------------------------------------
# 2. Load and prepare data
# --------------------------------------------------

print("\n[1/6] Loading dataset...")

df = pd.read_csv(DATA_PATH, usecols=FEATURES + [TARGET])

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=FEATURES + [TARGET])

X = df[FEATURES].astype(np.float32)
y = df[TARGET].astype(np.int8)

del df
gc.collect()

print("Dataset shape:", X.shape)
print("Target distribution:")
print(y.value_counts())

# --------------------------------------------------
# 3. Common stratified split
# --------------------------------------------------

print("\n[2/6] Creating common stratified split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Training positives:", int(y_train.sum()))
print("Testing positives:", int(y_test.sum()))

# --------------------------------------------------
# 4. Evaluation helper
# --------------------------------------------------

comparison = []
saved_predictions = {}

def evaluate_model(name, model, X_eval=None, threshold=0.5):
    if X_eval is None:
        X_eval = X_test

    probabilities = model.predict_proba(X_eval)[:, 1]
    predictions = (probabilities >= threshold).astype(np.int8)

    metrics = {
        "model": name,
        "threshold": threshold,
        "pr_auc": average_precision_score(y_test, probabilities),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
    }

    comparison.append(metrics)
    saved_predictions[name] = probabilities

    print("\n", name, "results:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    return metrics

# --------------------------------------------------
# 5. Logistic Regression
# --------------------------------------------------

print("\n[3/6] Training Logistic Regression...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LogisticRegression(
    class_weight="balanced",
    max_iter=300,
    solver="lbfgs",
    random_state=RANDOM_STATE,
)

lr.fit(X_train_scaled, y_train)

evaluate_model("Logistic Regression", lr, X_eval=X_test_scaled)

del lr, scaler, X_train_scaled, X_test_scaled
gc.collect()

# --------------------------------------------------
# 6. Random Forest
# --------------------------------------------------

print("\n[4/6] Training Random Forest...")

rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    max_features="sqrt",
    n_jobs=2,
    random_state=RANDOM_STATE,
)

rf.fit(X_train, y_train)

evaluate_model("Random Forest", rf)

rf_path = MODEL_DIR / "random_forest.joblib"

import joblib
joblib.dump(rf, rf_path)

del rf
gc.collect()

# --------------------------------------------------
# 7. XGBoost
# --------------------------------------------------

print("\n[5/6] Training XGBoost...")

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())
class_ratio = negative_count / positive_count

xgb = XGBClassifier(
    n_estimators=250,
    max_depth=5,
    learning_rate=0.08,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=class_ratio,
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    n_jobs=2,
    random_state=RANDOM_STATE,
)

xgb.fit(X_train, y_train)

evaluate_model("XGBoost", xgb)

joblib.dump(xgb, MODEL_DIR / "xgboost.joblib")

del xgb
gc.collect()

# --------------------------------------------------
# 8. CatBoost
# --------------------------------------------------

print("\n[6/6] Training benchmark CatBoost...")

cat = CatBoostClassifier(
    iterations=300,
    depth=6,
    learning_rate=0.1,
    loss_function="Logloss",
    eval_metric="PRAUC",
    class_weights=[1, 123],
    random_seed=RANDOM_STATE,
    thread_count=2,
    verbose=50,
    allow_writing_files=False,
)

cat.fit(X_train, y_train)

evaluate_model("CatBoost", cat)

cat.save_model(str(MODEL_DIR / "catboost_benchmark.cbm"))

del cat
gc.collect()

# --------------------------------------------------
# 9. Save comparison and predictions
# --------------------------------------------------

print("\nSaving benchmark results...")

comparison_df = pd.DataFrame(comparison)
comparison_df = comparison_df.sort_values(
    by="pr_auc", ascending=False
)

comparison_df.to_csv(
    RESULT_DIR / "backorder_model_comparison.csv",
    index=False,
)

prediction_df = pd.DataFrame({
    "actual": y_test.to_numpy(),
})

for model_name, probabilities in saved_predictions.items():
    safe_name = model_name.lower().replace(" ", "_")
    prediction_df[f"{safe_name}_probability"] = probabilities

prediction_df.to_csv(
    RESULT_DIR / "backorder_predictions.csv",
    index=False,
)

metadata = {
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "features": FEATURES,
    "target": TARGET,
    "training_rows": len(X_train),
    "testing_rows": len(X_test),
    "positive_training_rows": int(y_train.sum()),
    "positive_testing_rows": int(y_test.sum()),
    "note": (
        "All benchmark models use the same stratified split. "
        "These results are separate from the existing production "
        "CatBoost metrics."
    ),
}

with open(RESULT_DIR / "benchmark_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\n========== FINAL MODEL COMPARISON ==========")
print(comparison_df.to_string(index=False))

print("\nSaved files:")
print(RESULT_DIR / "backorder_model_comparison.csv")
print(RESULT_DIR / "backorder_predictions.csv")
print(RESULT_DIR / "benchmark_metadata.json")
print(MODEL_DIR)

print("\nBENCHMARK TRAINING COMPLETED.")
