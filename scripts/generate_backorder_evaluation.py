
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    average_precision_score
)

# Paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "results/backorder/backorder_predictions.csv"
OUTPUT_DIR = BASE_DIR / "results/backorder"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load saved predictions
df = pd.read_csv(DATA_PATH)

y_true = df["actual"]

models = {
    "Logistic Regression": "logistic_regression_probability",
    "Random Forest": "random_forest_probability",
    "XGBoost": "xgboost_probability",
    "CatBoost": "catboost_probability"
}

# 1. Confusion matrix for each model at threshold 0.5
for model_name, column in models.items():
    y_pred = (df[column] >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Backorder", "Backorder"]
    )

    display.plot()
    plt.title(f"{model_name} Confusion Matrix (0.5)")
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")
    plt.savefig(
        OUTPUT_DIR / f"{filename}_confusion_matrix.png",
        dpi=200
    )
    plt.close()

# 2. Precision-Recall curves
plt.figure(figsize=(9, 6))

for model_name, column in models.items():
    precision, recall, _ = precision_recall_curve(
        y_true, df[column]
    )
    ap = average_precision_score(y_true, df[column])

    plt.plot(recall, precision, label=f"{model_name} (AP={ap:.4f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "precision_recall_comparison.png", dpi=200)
plt.close()

print("Evaluation visualizations generated successfully!")
print("Saved in:", OUTPUT_DIR)

