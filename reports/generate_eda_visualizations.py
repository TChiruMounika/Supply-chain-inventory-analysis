
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# File paths
DATA_PATH = r"C:\Users\shiva\Downloads\ai ida project\supply_chain_fully_complete_ml_datasets\backorder_prediction_dataset.csv"
OUTPUT_DIR = "reports"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading backorder dataset...")
df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

# --------------------------------------------------
# 1. Target Distribution
# --------------------------------------------------

print("Generating target distribution...")

target_counts = df["BO"].value_counts().sort_index()

plt.figure(figsize=(8, 5))
ax = sns.barplot(
    x=["Not Backordered (0)", "Backordered (1)"],
    y=[target_counts.get(0, 0), target_counts.get(1, 0)]
)

plt.title("Backorder Target Distribution")
plt.xlabel("Target Class")
plt.ylabel("Number of Records")

for container in ax.containers:
    ax.bar_label(container, fmt="%.0f")

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "target_distribution.png"),
    dpi=300
)
plt.close()

# --------------------------------------------------
# 2. Correlation Heatmap
# --------------------------------------------------

print("Generating correlation heatmap...")

corr = df.drop(
    columns=["SKU", "source_dataset"]
).corr(numeric_only=True)

plt.figure(figsize=(14, 10))
sns.heatmap(
    corr,
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f",
    linewidths=0.3
)

plt.title("Backorder Dataset Correlation Heatmap")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "correlation_heatmap.png"),
    dpi=300
)
plt.close()

# --------------------------------------------------
# 3. Inventory Distribution
# --------------------------------------------------

print("Generating inventory distribution...")

plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="INV",
    bins=100,
    kde=False
)

plt.title("Inventory (INV) Distribution")
plt.xlabel("Inventory Value")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "inventory_distribution.png"),
    dpi=300
)
plt.close()

print("\nAll visualizations generated successfully!")

print("\nSaved files:")
for filename in [
    "target_distribution.png",
    "correlation_heatmap.png",
    "inventory_distribution.png"
]:
    print(os.path.join(OUTPUT_DIR, filename))
