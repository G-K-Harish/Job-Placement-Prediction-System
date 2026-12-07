
from pathlib import Path

import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# ============================================================
# 1. LOAD DATASET
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "HR_Job_Placement_Cleaned.csv"
)

df = pd.read_csv(DATA_PATH)

TARGET = "status"

X = df.drop(columns=[TARGET])
y = df[TARGET]

print("Dataset Shape:", df.shape)

print("\nTarget Distribution:")
print(y.value_counts(normalize=True).mul(100).round(2))

# ============================================================
# 2. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# ============================================================
# 3. IDENTIFY FEATURE TYPES
# ============================================================

numeric_features = X_train.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "string", "category", "bool"]
).columns.tolist()

# ============================================================
# 4. BUILD PREPROCESSING PIPELINES
# ============================================================

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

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

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ]
)

# ============================================================
# 5. DEFINE BASELINE AND BALANCED MODELS
# ============================================================

models = {
    "Logistic Regression - Baseline": LogisticRegression(
        max_iter=1000,
        random_state=42,
    ),

    "Logistic Regression - Balanced": LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced",
    ),

    "Decision Tree - Baseline": DecisionTreeClassifier(
        random_state=42,
    ),

    "Decision Tree - Balanced": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced",
    ),

    "Random Forest - Baseline": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    ),

    "Random Forest - Balanced": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    ),
}

# ============================================================
# 6. TRAIN AND EVALUATE ALL MODELS
# ============================================================

results = []

for model_name, classifier in models.items():

    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("=" * 65)

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", classifier),
        ]
    )

    # Train
    model_pipeline.fit(X_train, y_train)

    # Training predictions
    y_train_pred = model_pipeline.predict(X_train)

    train_f1 = f1_score(
        y_train,
        y_train_pred,
        pos_label="Placed",
        zero_division=0,
    )

    # Testing predictions
    y_pred = model_pipeline.predict(X_test)

    placed_index = list(
        model_pipeline.classes_
    ).index("Placed")

    y_probability = model_pipeline.predict_proba(
        X_test
    )[:, placed_index]

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        pos_label="Placed",
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label="Placed",
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label="Placed",
        zero_division=0,
    )

    auc = roc_auc_score(
        (y_test == "Placed").astype(int),
        y_probability,
    )

    f1_gap = train_f1 - f1

    # Display results
    print(f"\nTraining F1 : {train_f1:.4f}")
    print(f"Testing Accuracy: {accuracy:.4f}")
    print(f"Testing Precision: {precision:.4f}")
    print(f"Testing Recall: {recall:.4f}")
    print(f"Testing F1: {f1:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"F1 Gap: {f1_gap:.4f}")

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            y_pred,
            labels=["Not Placed", "Placed"],
        )
    )

    # Save results
    results.append({
        "Model": model_name,
        "Train F1": train_f1,
        "Test Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Test F1": f1,
        "ROC-AUC": auc,
        "F1 Gap": f1_gap,
    })

# ============================================================
# 7. COMPARE ALL MODELS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Test F1",
    ascending=False,
)

print("\n" + "=" * 65)
print("CLASS BALANCING EXPERIMENT RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))

# ============================================================
# 8. SAVE EXPERIMENT REPORT
# ============================================================

REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_PATH = (
    REPORT_DIR / "class_balance_comparison.csv"
)

results_df.to_csv(
    REPORT_PATH,
    index=False,
)

print("\nExperiment report saved successfully.")
print("Report Location:", REPORT_PATH)