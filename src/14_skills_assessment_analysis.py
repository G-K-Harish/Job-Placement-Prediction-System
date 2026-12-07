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

# 3. Inspect the required columns
print("Dataset shape:", df.shape)

print("\nRequired columns:")
print(
    df[
        [
            "skills_match_percentage",
            "technical_score",
            "aptitude_score",
            "communication_score",
            "status"
        ]
    ].head()
)

# 4. Calculate correlation between skills match and assessment scores

assessment_columns = [
    "technical_score",
    "aptitude_score",
    "communication_score"
]

print("\nSKILLS MATCH VS ASSESSMENT CORRELATION")

for column in assessment_columns:
    correlation = df["skills_match_percentage"].corr(df[column])
    print(f"{column}: {correlation:.4f}")


# 5. Create skills match categories

df["skills_match_level"] = pd.cut(
    df["skills_match_percentage"],
    bins=[0, 50, 75, 100],
    labels=["Low", "Medium", "High"],
    include_lowest=True
)


# 6. Analyse average assessment scores by skills match level

assessment_summary = (df.groupby("skills_match_level", observed=False)[assessment_columns].mean().round(2))

print("\nAVERAGE ASSESSMENT SCORES BY SKILLS MATCH LEVEL")
print(assessment_summary)

# 7. Calculate placement rates by skills match level

placement_summary = (
    df.groupby("skills_match_level", observed=False)
    .agg(total_candidates=("status", "size"),placed_candidates=("status", lambda x: (x == "Placed").sum()))
)

placement_summary["placement_rate_pct"] = (
    placement_summary["placed_candidates"]
    / placement_summary["total_candidates"]
    * 100
).round(2)

print("\nPLACEMENT RATE BY SKILLS MATCH LEVEL")
print(placement_summary)


# 8. Save analysis results

assessment_summary.to_csv(PROJECT_ROOT / "reports" / "assessment_by_skills_match.csv")

placement_summary.to_csv(PROJECT_ROOT / "reports" / "placement_by_skills_match.csv")

# 9. Create scatter plots

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, column in zip(axes, assessment_columns):
    ax.scatter(
        df["skills_match_percentage"],
        df[column],
        alpha=0.25,
        s=10
    )

    ax.set_title(f"Skills Match vs {column}")
    ax.set_xlabel("Skills Match Percentage")
    ax.set_ylabel(column.replace("_", " ").title())

plt.tight_layout()

plt.savefig(
    FIGURES_PATH / "skills_match_vs_assessment.png",
    dpi=150
)

plt.close()


# 10. Create placement rate bar chart

plt.figure(figsize=(8, 5))

plt.bar(
    placement_summary.index.astype(str),
    placement_summary["placement_rate_pct"]
)

plt.title("Placement Rate by Skills Match Level")
plt.xlabel("Skills Match Level")
plt.ylabel("Placement Rate (%)")

plt.tight_layout()

plt.savefig(
    FIGURES_PATH / "placement_rate_by_skills_match.png",
    dpi=150
)

plt.close()

print("\nSkills assessment analysis completed successfully.")


print("\nVALIDATION: SKILLS MATCH DISTRIBUTION")

print("Minimum skills match:", df["skills_match_percentage"].min())
print("Maximum skills match:", df["skills_match_percentage"].max())

print("\nCandidate counts by skills-match level:")
print(df["skills_match_level"].value_counts(dropna=False))

print("\nStatus distribution within each skills-match level:")
print(
    pd.crosstab(
        df["skills_match_level"],
        df["status"],
        margins=True
    )
)