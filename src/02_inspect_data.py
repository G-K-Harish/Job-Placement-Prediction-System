
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "HR_Job_Placement_Dataset.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "data_profile.txt"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Build a data quality report
report = []

report.append("JOB ACCEPTANCE PREDICTION SYSTEM")
report.append("=" * 40)

report.append(f"\nDataset shape: {df.shape}")
report.append(f"Total records: {df.shape[0]}")
report.append(f"Total columns: {df.shape[1]}")

report.append("\nCOLUMN INFORMATION")
report.append("-" * 40)
report.append(df.dtypes.to_string())

report.append("\nMISSING VALUES")
report.append("-" * 40)
missing = df.isna().sum()
missing_report = pd.DataFrame({
    "Missing_Count": missing,
    "Missing_Percentage": (missing / len(df) * 100).round(2)
})
report.append(
    missing_report[missing_report["Missing_Count"] > 0]
    .sort_values("Missing_Count", ascending=False)
    .to_string()
)

report.append(f"\nExact duplicate rows: {df.duplicated().sum()}")

report.append("\nTARGET DISTRIBUTION: status")
report.append("-" * 40)
report.append(df["status"].value_counts(dropna=False).to_string())
report.append("\nTarget percentages:")
report.append(
    (df["status"].value_counts(normalize=True, dropna=False) * 100)
    .round(2).to_string()
)

report.append("\nFIRST FIVE RECORDS")
report.append("-" * 40)
report.append(df.head().to_string(index=False))

# Save report
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

print("\n".join(report))
print(f"\nReport saved to: {REPORT_PATH}")
