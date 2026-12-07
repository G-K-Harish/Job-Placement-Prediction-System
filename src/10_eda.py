
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# 1. Define paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "HR_Job_Placement_Cleaned.csv"
)

REPORTS_PATH = PROJECT_ROOT / "reports"
FIGURES_PATH = REPORTS_PATH / "figures"

# 2. Create output folders
FIGURES_PATH.mkdir(parents=True, exist_ok=True)

# 3. Load the cleaned dataset
df = pd.read_csv(DATA_PATH)

print("EXPLORATORY DATA ANALYSIS")
print("=" * 50)
print(f"Dataset shape: {df.shape}")

# 4. Examine the target distribution
print("\n1. Placement status distribution")
print(df["status"].value_counts())
print("\nPlacement status percentages:")
print(
    df["status"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# 5. Summarize numerical features
numeric_columns = df.select_dtypes(
    include="number"
).columns.tolist()

numeric_summary = df[numeric_columns].describe().T.round(2)

print("\n2. Numerical feature summary")
print(numeric_summary.to_string())

numeric_summary.to_csv(REPORTS_PATH / "numeric_summary.csv")

# 6. Compare average scores by placement status
score_columns = [
    "ssc_percentage",
    "hsc_percentage",
    "degree_percentage",
    "technical_score",
    "aptitude_score",
    "communication_score",
    "skills_match_percentage",
]

score_means = (df.groupby("status")[score_columns].mean().T.round(2))

print("\n3. Average scores by placement status")
print(score_means.to_string())

score_means.to_csv(REPORTS_PATH / "score_means_by_status.csv")

# 7. Plot placement status distribution
status_counts = df["status"].value_counts()

plt.figure(figsize=(7, 5))
status_counts.plot(kind="bar")
plt.title("Placement Status Distribution")
plt.xlabel("Status")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(
    FIGURES_PATH / "placement_status_distribution.png",
    dpi=150
)
plt.close()

# 8. Plot average scores by status
score_means.plot(kind="bar", figsize=(11, 6))
plt.title("Average Academic and Assessment Scores by Status")
plt.xlabel("Score Feature")
plt.ylabel("Average Score")
plt.xticks(rotation=35, ha="right")
plt.legend(title="Placement Status")
plt.tight_layout()
plt.savefig(
    FIGURES_PATH / "average_scores_by_status.png",
    dpi=150
)
plt.close()

# 9. Report missing values
missing_summary = (df.isna().sum().to_frame(name="missing_count"))

missing_summary["missing_percentage"] = (df.isna().mean() * 100).round(2)

missing_summary = missing_summary.sort_values("missing_count",ascending=False)

print("\n4. Features with the most missing values")
print(missing_summary.head(10).to_string())

missing_summary.to_csv(REPORTS_PATH / "missing_value_summary.csv")

print("\nEDA completed.")
print(f"Reports saved in: {REPORTS_PATH}")
print(f"Charts saved in: {FIGURES_PATH}")
