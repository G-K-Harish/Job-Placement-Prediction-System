
from pathlib import Path
import pandas as pd

# 1. Locate and load the dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "HR_Job_Placement_Dataset.csv"

df = pd.read_csv(DATA_PATH)

print("INVESTIGATION OF SUSPICIOUS RECORDS")
print("=" * 50)

# 2. Investigate expected salary below previous salary
salary_flag = (
    df["expected_ctc_lpa"] < df["previous_ctc_lpa"]
)

salary_rows = df.loc[
    salary_flag,
    ["previous_ctc_lpa", "expected_ctc_lpa", "years_of_experience", "status"]
]

print("\n1. Expected salary below previous salary")
print(f"Flagged records: {len(salary_rows):,}")
print(f"Percentage of dataset: {len(salary_rows) / len(df) * 100:.2f}%")

print("\nSalary difference summary (expected - previous):")
print(
    (salary_rows["expected_ctc_lpa"] - salary_rows["previous_ctc_lpa"])
    .describe()
    .round(2)
)

print("\nFirst 10 flagged salary records:")
print(salary_rows.head(10).to_string(index=False))

# 3. Investigate experience relative to age
experience_flag = (
    df["years_of_experience"] > df["age_years"] - 18
)

experience_rows = df.loc[
    experience_flag,
    ["age_years", "years_of_experience", "degree_percentage", "status"]
]

print("\n\n2. Experience-age screening")
print(f"Flagged records: {len(experience_rows):,}")
print(f"Percentage of dataset: {len(experience_rows) / len(df) * 100:.2f}%")

print("\nFirst 10 flagged experience records:")
print(experience_rows.head(10).to_string(index=False))

# 4. Compare the target distribution in flagged and unflagged salary records
print("\n\n3. Placement status comparison")
print("Flagged salary records:")
print(df.loc[salary_flag, "status"].value_counts(normalize=True).mul(100).round(2))

print("\nUnflagged salary records:")
print(df.loc[~salary_flag, "status"].value_counts(normalize=True).mul(100).round(2))

print("\nInvestigation complete. Original data was not modified.")
