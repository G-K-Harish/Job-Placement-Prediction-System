
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (PROJECT_ROOT/ "data"/ "processed"/ "HR_Job_Placement_Cleaned.csv")

df = pd.read_csv(DATA_PATH)

print("MODEL DATA PREPARATION")
print("=" * 50)

# 1. Separate target and input features
TARGET = "status"

X = df.drop(columns=[TARGET])
y = df[TARGET]

# 2. Check the target
print("\n1. Target validation")
print(y.value_counts())
print("Missing target values:", y.isna().sum())

# 3. Identify numeric and categorical columns
numeric_features = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "string", "category", "bool"]
).columns.tolist()

print("\n2. Feature inventory")
print("Total input features:", X.shape[1])
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

print("\nNumeric columns:")
print(numeric_features)

print("\nCategorical columns:")
print(categorical_features)

# 4. Check feature missingness
print("\n3. Features with missing values")
missing = X.isna().sum()
print(missing[missing > 0].sort_values(ascending=False).to_string())

# 5. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\n4. Train-test split")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target percentages:")
print(y_train.value_counts(normalize=True).mul(100).round(2))

print("\nTesting target percentages:")
print(y_test.value_counts(normalize=True).mul(100).round(2))

print("\nPreparation complete. No model has been trained.")
