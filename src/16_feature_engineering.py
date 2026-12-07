import pandas as pd
from pathlib import Path

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "HR_Job_Placement_Cleaned.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "HR_Job_Placement_Feature_Engineered.csv"

# 2. Load cleaned dataset
df = pd.read_csv(INPUT_FILE)

# 3. Create experience categories
df["experience_category"] = pd.cut(
    df["years_of_experience"],
    bins=[-0.001, 0, 2, float("inf")],
    labels=["Fresher", "Junior", "Experienced"]
)

# 4. Create academic performance categories
academic_columns = [
    "ssc_percentage",
    "hsc_percentage",
    "degree_percentage"
]

for column in academic_columns:
    new_column = column.replace("_percentage", "_performance")

    df[new_column] = pd.cut(
        df[column],
        bins=[-float("inf"), 60, 75, float("inf")],
        labels=["Low", "Medium", "High"],
        right=False
    )

# 5. Categorise skills match
df["skills_match_level"] = pd.cut(
    df["skills_match_percentage"],
    bins=[-float("inf"), 50, 75, float("inf")],
    labels=["Low", "Medium", "High"],
    right=False
)

# 6. Display feature engineering results
new_features = [
    "experience_category",
    "ssc_performance",
    "hsc_performance",
    "degree_performance",
    "skills_match_level"
]

print("\nNEW FEATURE DISTRIBUTIONS")

for column in new_features:
    print(f"\n{column}")
    print(df[column].value_counts(dropna=False))

# 7. Save feature-engineered dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\nFeature engineering completed!")
print("Final dataset shape:", df.shape)
print("Saved to:", OUTPUT_FILE)