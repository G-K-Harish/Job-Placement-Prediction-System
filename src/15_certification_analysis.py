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

FIGURES_PATH = PROJECT_ROOT / "reports" / "figures"
FIGURES_PATH.mkdir(parents=True, exist_ok=True)

# 2. Load dataset
df = pd.read_csv(DATA_PATH)

# 3. Analyse certification count by status
certification_summary = (
    df.groupby("certifications_count")
    .agg(
        total_candidates=("status", "size"),
        placed_candidates=(
            "status",
            lambda x: (x == "Placed").sum()
        )
    )
)

# 4. Calculate placement rate
certification_summary["placement_rate_pct"] = (
    certification_summary["placed_candidates"]
    / certification_summary["total_candidates"]
    * 100
).round(2)

print("\nCERTIFICATION COUNT VS PLACEMENT")
print(certification_summary)

# 5. Save results
certification_summary.to_csv(
    PROJECT_ROOT / "reports" / "certification_analysis.csv"
)

# 6. Create chart
plt.figure(figsize=(9, 5))

plt.bar(
    certification_summary.index.astype(str),
    certification_summary["placement_rate_pct"]
)

plt.title("Placement Rate by Certification Count")
plt.xlabel("Number of Certifications")
plt.ylabel("Placement Rate (%)")

plt.tight_layout()

plt.savefig(
    FIGURES_PATH / "certification_placement_rate.png",
    dpi=150
)

plt.close()

print("\nCertification analysis completed.")