
from pathlib import Path
import pandas as pd

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "HR_Job_Placement_Dataset.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "HR_Job_Placement_Cleaned.csv"
)

REPORT_PATH = PROJECT_ROOT / "reports" / "cleaning_report.txt"

# 2. Load the original dataset
df = pd.read_csv(DATA_PATH)

original_rows = len(df)
original_columns = len(df.columns)
original_missing = int(df.isna().sum().sum())
original_duplicates = int(df.duplicated().sum())

print("DATA CLEANING")
print("=" * 45)
print(f"Original rows: {original_rows:,}")
print(f"Original columns: {original_columns}")
print(f"Original exact duplicates: {original_duplicates:,}")

# 3. Remove unnecessary whitespace from text columns
text_columns = df.select_dtypes(include=["object", "string"]).columns

for column in text_columns:
    df[column] = df[column].str.strip()

print("\nWhitespace normalization completed.")

# 4. Standardize known category variants
df["gender"] = df["gender"].str.lower().map(
    {"male": "Male", "female": "Female"}
).where(df["gender"].notna(), df["gender"])

df["internship_experience"] = (
    df["internship_experience"]
    .str.lower()
    .map({"yes": "Yes", "no": "No"})
    .where(df["internship_experience"].notna(),
           df["internship_experience"])
)

print("Known category variants standardized.")

# 5. Count duplicates after text normalization
duplicates_after_normalization = int(df.duplicated().sum())

# 6. Remove exact duplicate rows from this copy
df = df.drop_duplicates().copy()

rows_removed = original_rows - len(df)

# 7. Preserve missing values for later pipeline-based imputation
remaining_missing = int(df.isna().sum().sum())

# 8. Save the processed dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

# 9. Write a cleaning report
report = [
    "DATA CLEANING REPORT",
    "=" * 45,
    f"Original rows: {original_rows}",
    f"Original columns: {original_columns}",
    f"Original exact duplicates: {original_duplicates}",
    f"Duplicates after text normalization: {duplicates_after_normalization}",
    f"Rows removed as duplicates: {rows_removed}",
    f"Final rows: {len(df)}",
    f"Final columns: {len(df.columns)}",
    f"Missing values before cleaning: {original_missing}",
    f"Missing values after cleaning: {remaining_missing}",
    f"Output file: {OUTPUT_PATH}",
    "",
    "Missing values were not imputed.",
    "Suspicious salary and experience records were retained.",
    "The original raw dataset was not modified.",
]

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

print("\nCLEANING SUMMARY")
print("=" * 45)
print(f"Duplicates after normalization: {duplicates_after_normalization:,}")
print(f"Rows removed: {rows_removed:,}")
print(f"Final dataset shape: {df.shape}")
print(f"Missing values remaining: {remaining_missing:,}")
print(f"\nCleaned dataset saved to: {OUTPUT_PATH}")
print(f"Report saved to: {REPORT_PATH}")
