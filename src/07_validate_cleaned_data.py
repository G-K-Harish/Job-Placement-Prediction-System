
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "HR_Job_Placement_Dataset.csv"
CLEAN_PATH = (PROJECT_ROOT / "data" / "processed"/ "HR_Job_Placement_Cleaned.csv")

raw = pd.read_csv(RAW_PATH)
clean = pd.read_csv(CLEAN_PATH)

print("CLEANED DATA VALIDATION")
print("=" * 45)

print(f"Raw dataset shape: {raw.shape}")
print(f"Cleaned dataset shape: {clean.shape}")

print("\n1. Column consistency")
print("Same columns:", list(raw.columns) == list(clean.columns))

print("\n2. Duplicate check")
print("Remaining exact duplicates:", clean.duplicated().sum())

print("\n3. Missing values")
print("Raw missing cells:", raw.isna().sum().sum())
print("Cleaned missing cells:", clean.isna().sum().sum())

print("\n4. Target distribution")
print(clean["status"].value_counts())
print("\nTarget percentages:")
print(clean["status"].value_counts(normalize=True).mul(100).round(2))

print("\n5. Standardized categories")
print("Gender:", sorted(clean["gender"].dropna().unique()))
print(
    "Internship experience:",
    sorted(clean["internship_experience"].dropna().unique())
)

print("\n6. Raw dataset unchanged check")
print("Raw row count remains:", len(raw))

print("\nValidation complete.")
