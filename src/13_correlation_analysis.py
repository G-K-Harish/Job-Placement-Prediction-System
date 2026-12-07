from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (PROJECT_ROOT/ "data"/ "processed"/ "HR_Job_Placement_Cleaned.csv")

FIGURES_PATH = PROJECT_ROOT / "reports" / "figures"

FIGURES_PATH.mkdir(parents=True, exist_ok=True)

# 2. Load the cleaned dataset
df = pd.read_csv(DATA_PATH)

# 3. Select numerical columns
numeric_df = df.select_dtypes(include="number")

# 4. Calculate the correlation matrix
correlation_matrix = numeric_df.corr(method="pearson")

# 5. Display and save the correlation matrix
print("\nCORRELATION MATRIX")
print(correlation_matrix.round(2).to_string())

correlation_matrix.to_csv(PROJECT_ROOT / "reports" / "correlation_matrix.csv")


# 6. Create the heatmap
plt.figure(figsize=(13, 10))

image = plt.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)
for i in range(len(correlation_matrix.columns)):
    for j in range(len(correlation_matrix.columns)):
        plt.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=7
        )
plt.colorbar(image, label="Pearson Correlation")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.title("Correlation Heatmap - Numerical Features")

plt.tight_layout()

plt.savefig(
    FIGURES_PATH / "correlation_heatmap.png",
    dpi=150
)

plt.close()

print("\nCorrelation analysis completed.")