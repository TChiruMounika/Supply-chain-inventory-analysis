
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "backend/models/backorder/shap_feature_importance.csv"
OUTPUT_PATH = BASE_DIR / "results/backorder/shap_feature_importance.png"

df = pd.read_csv(DATA_PATH)
df = df.sort_values("Mean_SHAP_Impact", ascending=True)

plt.figure(figsize=(9, 7))
plt.barh(df["Feature"], df["Mean_SHAP_Impact"])

plt.xlabel("Mean Absolute SHAP Impact")
plt.ylabel("Feature")
plt.title("CatBoost Backorder Model - SHAP Feature Importance")
plt.tight_layout()

plt.savefig(OUTPUT_PATH, dpi=200)
plt.close()

print("SHAP visualization generated successfully!")
print("Saved at:", OUTPUT_PATH)

