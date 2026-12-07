import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "HR_Job_Placement_Feature_Engineered.csv"

df = pd.read_csv(INPUT_FILE)

features = [
    "experience_category",
    "ssc_performance",
    "hsc_performance",
    "degree_performance",
    "skills_match_level"
]

for feature in features:
    print(f"\n{'=' * 50}")
    print(f"PLACEMENT ANALYSIS: {feature}")
    print("=" * 50)

    result = df.groupby(feature, observed=False)["status"].agg(
        total_candidates="count",
        placed=lambda x: (x == "Placed").sum(),
        placement_rate=lambda x: (x == "Placed").mean() * 100
    )

    print(result.round(2))