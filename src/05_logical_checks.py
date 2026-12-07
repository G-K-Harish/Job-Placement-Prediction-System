
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "HR_Job_Placement_Dataset.csv"
)

df = pd.read_csv(DATA_PATH)

print("LOGICAL CONSISTENCY CHECKS")
print("=" * 40)

# 1. Check whether percentage-like scores are between 0 and 100
score_columns = [
    "ssc_percentage",
    "hsc_percentage",
    "degree_percentage",
    "technical_score",
    "aptitude_score",
    "communication_score",
    "skills_match_percentage",
]

print("\n1. Scores outside 0-100")

for column in score_columns:
    invalid = df[column].notna() & ~df[column].between(0, 100)
    print(f"{column}: {invalid.sum()} suspicious records")

# 2. Check counts and durations for negative values
nonnegative_columns = [
    "age_years",
    "certifications_count",
    "years_of_experience",
    "previous_ctc_lpa",
    "expected_ctc_lpa",
    "notice_period_days",
    "employment_gap_months",
]

print("\n2. Negative values")

for column in nonnegative_columns:
    invalid = df[column].notna() & (df[column] < 0)
    print(f"{column}: {invalid.sum()} suspicious records")

# 3. Check whether expected salary is below previous salary
salary_comparison = (
    df["expected_ctc_lpa"].notna()
    & df["previous_ctc_lpa"].notna()
    & (df["expected_ctc_lpa"] < df["previous_ctc_lpa"])
)

print("\n3. Salary comparison")
print(
    "Expected salary below previous salary:",
    salary_comparison.sum()
)

# 4. Check the relationship between experience and age
experience_check = (
    df["years_of_experience"] > df["age_years"] - 18
)

print("\n4. Experience-age screening")
print(
    "Records needing investigation:",
    experience_check.sum()
)

print("\nChecks completed. Original data was not modified.")
