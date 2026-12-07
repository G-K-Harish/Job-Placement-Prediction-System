
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "HR_Job_Placement_Cleaned.csv"
)

FIGURES_PATH = PROJECT_ROOT / "reports" / "figures"
FIGURES_PATH.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

features = [
    "technical_score",
    "skills_match_percentage",
    "communication_score",
    "aptitude_score",
    "years_of_experience",
    "certifications_count",
]

print("NUMERICAL FEATURE DISTRIBUTIONS")
print("=" * 50)

for feature in features:
    print(f"\n{feature}")

    print(
        df.groupby("status")[feature]
        .agg(["count", "mean", "median", "std"])
        .round(2)
        .to_string()
    )

    groups = [
        df.loc[df["status"] == "Not Placed", feature].dropna(),
        df.loc[df["status"] == "Placed", feature].dropna(),
    ]

    plt.figure(figsize=(8, 5))
    plt.boxplot(
        groups,
        tick_labels=["Not Placed", "Placed"],
    )
    plt.title(f"{feature.replace('_', ' ').title()} by Placement Status")
    plt.xlabel("Placement Status")
    plt.ylabel(feature.replace("_", " ").title())
    plt.tight_layout()

    plt.savefig(
        FIGURES_PATH / f"boxplot_{feature}.png",
        dpi=150,
    )
    plt.close()

print("\nDistribution analysis completed.")
print(f"Charts saved in: {FIGURES_PATH}")
