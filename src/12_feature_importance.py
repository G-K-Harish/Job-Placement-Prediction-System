
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "job_placement_pipeline.joblib"
)

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD SAVED MODEL
# ============================================================

print("Loading trained model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

print("Model loaded successfully.")
print("Classifier:", type(classifier).__name__)


# ============================================================
# 3. EXTRACT FEATURE IMPORTANCE
# ============================================================

if not hasattr(classifier, "feature_importances_"):
    raise TypeError(
        "The selected classifier does not support "
        "feature_importances_."
    )

feature_names = preprocessor.get_feature_names_out()

importance_values = classifier.feature_importances_

if len(feature_names) != len(importance_values):
    raise ValueError(
        "Feature names and importance values do not match."
    )

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values,
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False,
).reset_index(drop=True)

print("\nTOP 15 TRANSFORMED FEATURES")
print("-" * 60)

print(
    importance_df.head(15).to_string(index=False)
)



# ============================================================
# 4. AGGREGATE IMPORTANCE BY ORIGINAL FEATURE
# ============================================================

# Obtain the actual transformer names and their input columns.
# This avoids assuming that transformers are named "numeric"
# or "categorical".

transformer_columns = {}

for transformer_name, transformer, columns in preprocessor.transformers_:

    if transformer_name == "remainder":
        continue

    if isinstance(columns, str):
        columns = [columns]

    else:
        columns = list(columns)

    transformer_columns[transformer_name] = columns


def get_original_feature(transformed_name):

    # Identify the transformer prefix.
    if "__" not in transformed_name:
        raise ValueError(
            f"Unexpected transformed feature: {transformed_name}"
        )

    transformer_name, encoded_name = transformed_name.split(
        "__", 1
    )

    if transformer_name not in transformer_columns:
        raise ValueError(
            f"Unknown transformer: {transformer_name}"
        )

    original_columns = transformer_columns[transformer_name]

    # Numeric features retain their original column names.
    if encoded_name in original_columns:
        return encoded_name

    # One-hot encoded categorical features contain
    # the original column name followed by an underscore
    # and the encoded category.
    matching_columns = [
        column
        for column in original_columns
        if encoded_name.startswith(column + "_")
    ]

    if not matching_columns:
        raise ValueError(
            f"Could not map feature: {transformed_name}"
        )

    # Longest match avoids ambiguous column-name matches.
    return max(matching_columns, key=len)


importance_df["Original Feature"] = (
    importance_df["Feature"].apply(get_original_feature)
)

original_importance = (
    importance_df
    .groupby("Original Feature", as_index=False)["Importance"]
    .sum()
    .sort_values(
        by="Importance",
        ascending=False,
    )
    .reset_index(drop=True)
)

print("\nFEATURE IMPORTANCE BY ORIGINAL FEATURE")
print("-" * 60)

print(
    original_importance.to_string(index=False)
)

# ============================================================
# 5. SAVE FEATURE IMPORTANCE REPORTS
# ============================================================

transformed_path = (
    REPORT_DIR / "transformed_feature_importance.csv"
)

original_path = (
    REPORT_DIR / "feature_importance.csv"
)

importance_df.to_csv(
    transformed_path,
    index=False,
)

original_importance.to_csv(
    original_path,
    index=False,
)

print("\nFeature importance reports saved:")
print(transformed_path)
print(original_path)


# ============================================================
# 6. VISUALIZE TOP 15 ORIGINAL FEATURES
# ============================================================

top_features = original_importance.head(15).sort_values(
    by="Importance",
    ascending=True,
)

plt.figure(figsize=(11, 7))

plt.barh(
    top_features["Original Feature"],
    top_features["Importance"],
)

plt.xlabel("Feature Importance")
plt.ylabel("Original Feature")

plt.title(
    "Top 15 Features Influencing Random Forest Predictions"
)

plt.tight_layout()

chart_path = (
    FIGURE_DIR / "feature_importance.png"
)

plt.savefig(
    chart_path,
    dpi=300,
    bbox_inches="tight",
)

plt.show()

print("\nFeature importance chart saved:")
print(chart_path)

print("\nFeature importance analysis completed.")
