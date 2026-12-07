from pathlib import Path
import numpy as np
from scipy import sparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# 1. Load the cleaned dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "HR_Job_Placement_Cleaned.csv"
)

df = pd.read_csv(DATA_PATH)

# 2. Separate features and target
X = df.drop(columns=["status"])
y = df["status"]

# 3. Split before fitting any preprocessing steps
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# 4. Identify numeric and categorical columns
numeric_features = X_train.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "string", "category", "bool"]
).columns.tolist()

# 5. Build the numeric preprocessing pipeline
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

# 6. Build the categorical preprocessing pipeline
categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown",
            ),
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ]
)

# 7. Apply the correct pipeline to each feature type
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        (
            "categorical",
            categorical_pipeline,
            categorical_features,
        ),
    ]
)

# 8. Learn preprocessing from training data only
X_train_processed = preprocessor.fit_transform(X_train)

# 9. Apply the learned preprocessing to test data
X_test_processed = preprocessor.transform(X_test)

# 10. Display validation results
print("PREPROCESSING RESULTS")
print("=" * 50)

print("Original training shape:", X_train.shape)
print("Original testing shape:", X_test.shape)

print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

print(
    "Number of output features:",
    len(preprocessor.get_feature_names_out()),
)

print("\nSample transformed feature names:")
print(preprocessor.get_feature_names_out()[:15])

print("\nPreprocessing complete. No model has been trained.")

if sparse.issparse(X_train_processed):
    missing_count = np.isnan(X_train_processed.data).sum()
else:
    missing_count = np.isnan(X_train_processed).sum()

print("Missing values after preprocessing:", missing_count)