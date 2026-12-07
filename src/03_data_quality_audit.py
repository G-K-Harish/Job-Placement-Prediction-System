
from pathlib import Path
import pandas as pd

# 1. Locate the project and load the original dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (PROJECT_ROOT/ "data"/ "raw"/ "HR_Job_Placement_Dataset.csv")

REPORT_PATH = PROJECT_ROOT / "reports" / "data_quality_audit.txt"

df = pd.read_csv(DATA_PATH)

# 2. Identify categorical columns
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
    "status",
]

report = []

report.append("DATA QUALITY AUDIT")
report.append("=" * 50)

# 3. Inspect the actual category values
report.append("\n1. CATEGORICAL VALUE INSPECTION")
report.append("-" * 50)

for column in categorical_columns:
    report.append(f"\nColumn: {column}")

    counts = df[column].value_counts(dropna=False)

    report.append(counts.to_string())

    # Normalize text for comparison only.
    # This does NOT modify the original DataFrame.
    normalized = (
        df[column]
        .dropna()
        .astype("string")
        .str.strip()
        .str.lower()
    )

    raw_values = df.loc[
        df[column].notna(), column
    ].astype("string")

    comparison = pd.DataFrame({
        "raw": raw_values,
        "normalized": normalized,
    })

    variants = (
        comparison.groupby("normalized")["raw"]
        .agg(lambda values: sorted(set(values)))
    )

    report.append("Possible formatting variants:")

    found_variant = False

    for canonical_value, raw_values in variants.items():
        if len(raw_values) > 1:
            report.append(
                f"  {canonical_value}: {raw_values}"
            )
            found_variant = True

    if not found_variant:
        report.append("  None detected")

# 4. Check numeric ranges
report.append("\n\n2. NUMERIC RANGE INSPECTION")
report.append("-" * 50)

numeric_columns = df.select_dtypes(
    include="number"
).columns

numeric_summary = df[numeric_columns].agg(
    ["min", "max", "nunique"]
).T

numeric_summary["missing"] = df[numeric_columns].isna().sum()

report.append(numeric_summary.to_string())

# 5. Check missing target values
report.append("\n\n3. TARGET QUALITY")
report.append("-" * 50)

report.append(
    f"Missing status values: {df['status'].isna().sum()}"
)

report.append(
    f"Unexpected status values: "
    f"{sorted(set(df['status'].dropna()) - {'Placed', 'Not Placed'})}"
)

# 6. Investigate exact duplicates without deleting them
report.append("\n\n4. DUPLICATE INVESTIGATION")
report.append("-" * 50)

duplicate_mask = df.duplicated(keep=False)

report.append(
    f"Rows belonging to duplicate groups: "
    f"{duplicate_mask.sum()}"
)

report.append(
    f"Extra exact duplicate rows: "
    f"{df.duplicated().sum()}"
)

report.append("\nStatus distribution among duplicate-group rows:")

report.append(
    df.loc[duplicate_mask, "status"]
    .value_counts(dropna=False)
    .to_string()
)

report.append("\nFirst five duplicate-group examples:")

report.append(
    df.loc[duplicate_mask].head().to_string(index=False)
)

# 7. Check whether missing values overlap
report.append("\n\n5. MISSINGNESS OVERLAP")
report.append("-" * 50)

missingness = (
    df.isna().sum(axis=1)
    .value_counts()
    .sort_index()
)

report.append(
    "Number of missing fields per row:\n"
    + missingness.to_string()
)

# 8. Save and print the report
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

REPORT_PATH.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n".join(report))

print(f"\nReport saved to: {REPORT_PATH}")
