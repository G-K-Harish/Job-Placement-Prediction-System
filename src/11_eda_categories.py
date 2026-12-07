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

REPORTS_PATH = PROJECT_ROOT / "reports"
FIGURES_PATH = REPORTS_PATH / "figures"

FIGURES_PATH.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

categorical_columns = [
    "gender",
    "degree_specialization",
    "internship_experience",
    "career_switch_willingness",
    "relevant_experience",
    "company_tier",
    "job_role_match",
    "competition_level",
    "bond_requirement",
    "layoff_history",
    "relocation_willingness",
]

print("CATEGORICAL FEATURE ANALYSIS")
print("=" * 50)

all_summaries = []

for column in categorical_columns:
    category = df[column].fillna("Missing").astype(str)

    # Calculate the percentage of Placed records in each category.
    summary = (
        pd.DataFrame({
            "category": category,
            "status": df["status"],
        })
        .groupby("category")["status"]
        .agg(
            total_records="size",
            placed_count=lambda s: (s == "Placed").sum(),
        )
        .reset_index()
    )

    summary["feature"] = column
    summary["placement_rate_pct"] = (
        summary["placed_count"]
        / summary["total_records"]
        * 100
    ).round(2)

    all_summaries.append(summary)

    print(f"\n{column}")
    print(
        summary[
            ["category", "total_records", "placed_count",
             "placement_rate_pct"]
        ]
        .sort_values("placement_rate_pct", ascending=False)
        .to_string(index=False)
    )

    # Plot placement rate by category
    plot_data = summary.sort_values(
        "placement_rate_pct",
        ascending=False,
    )

    plt.figure(figsize=(9, 5))
    plt.bar(
        plot_data["category"],
        plot_data["placement_rate_pct"],
    )
    plt.title(f"Placement Rate by {column.replace('_', ' ').title()}")
    plt.xlabel(column.replace("_", " ").title())
    plt.ylabel("Placed Records (%)")
    plt.ylim(0, 100)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    plt.savefig(
        FIGURES_PATH / f"placement_rate_by_{column}.png",
        dpi=150,
    )
    plt.close()

# Save one combined report
combined = pd.concat(all_summaries, ignore_index=True)

combined.to_csv(
    REPORTS_PATH / "categorical_placement_analysis.csv",
    index=False,
)

print("\n" + "=" * 50)
print("Categorical analysis completed.")
print(f"Report: {REPORTS_PATH / 'categorical_placement_analysis.csv'}")
print(f"Charts: {FIGURES_PATH}")
