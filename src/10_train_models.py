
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
    classification_report,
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
print(y.value_counts())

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

print("\nNumeric Features:", len(numeric_features))
print("Categorical Features:", len(categorical_features))

# ============================================================
# 4. NUMERICAL PREPROCESSING
# ============================================================

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

# ============================================================
# 5. CATEGORICAL PREPROCESSING
# ============================================================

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

# ============================================================
# 6. COMBINE PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ]
)

# ============================================================
# 7. DEFINE MODELS
# ============================================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42,
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    ),
}

# ============================================================
# 8. TRAIN AND VALIDATE MODELS
# ============================================================

results = []

for model_name, classifier in models.items():

    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("=" * 65)

    # Create an independent preprocessing pipeline
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", classifier),
        ]
    )

    # --------------------------------------------------------
    # 8.1 TRAIN MODEL
    # --------------------------------------------------------

    model_pipeline.fit(X_train, y_train)

    # --------------------------------------------------------
    # 8.2 TRAINING PREDICTIONS
    # --------------------------------------------------------

    y_train_pred = model_pipeline.predict(X_train)

    train_accuracy = accuracy_score(
        y_train,
        y_train_pred,
    )

    train_f1 = f1_score(
        y_train,
        y_train_pred,
        pos_label="Placed",
        zero_division=0,
    )

    print("\nTRAINING PERFORMANCE")
    print("-" * 40)

    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Training F1 Score: {train_f1:.4f}")

    # --------------------------------------------------------
    # 8.3 TESTING PREDICTIONS
    # --------------------------------------------------------

    y_pred = model_pipeline.predict(X_test)

    # Probability for the Placed class
    placed_index = list(
        model_pipeline.classes_
    ).index("Placed")

    y_probability = model_pipeline.predict_proba(
        X_test
    )[:, placed_index]

    # --------------------------------------------------------
    # 8.4 TESTING METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred,
    )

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

    # --------------------------------------------------------
    # 8.5 CALCULATE PERFORMANCE GAP
    # --------------------------------------------------------

    accuracy_gap = train_accuracy - accuracy
    f1_gap = train_f1 - f1

    # --------------------------------------------------------
    # 8.6 DISPLAY TESTING PERFORMANCE
    # --------------------------------------------------------

    print("\nTESTING PERFORMANCE")
    print("-" * 40)

    print(f"Testing Accuracy : {accuracy:.4f}")
    print(f"Testing Precision: {precision:.4f}")
    print(f"Testing Recall   : {recall:.4f}")
    print(f"Testing F1 Score : {f1:.4f}")
    print(f"Testing ROC-AUC  : {auc:.4f}")

    print("\nPERFORMANCE GAP")
    print("-" * 40)

    print(f"Accuracy Gap: {accuracy_gap:.4f}")
    print(f"F1 Gap      : {f1_gap:.4f}")

    # --------------------------------------------------------
    # 8.7 CONFUSION MATRIX
    # --------------------------------------------------------

    print("\nCONFUSION MATRIX")
    print("-" * 40)

    print(
        confusion_matrix(
            y_test,
            y_pred,
            labels=["Not Placed", "Placed"],
        )
    )

    # --------------------------------------------------------
    # 8.8 CLASSIFICATION REPORT
    # --------------------------------------------------------

    print("\nCLASSIFICATION REPORT")
    print("-" * 40)

    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0,
        )
    )

    # --------------------------------------------------------
    # 8.9 STORE RESULTS
    # --------------------------------------------------------

    results.append({
        "Model": model_name,
        "Train Accuracy": train_accuracy,
        "Test Accuracy": accuracy,
        "Train F1": train_f1,
        "Test F1": f1,
        "Precision": precision,
        "Recall": recall,
        "ROC-AUC": auc,
        "Accuracy Gap": accuracy_gap,
        "F1 Gap": f1_gap,
    })

# ============================================================
# 9. COMPARE MODELS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Test F1",
    ascending=False,
)

print("\n" + "=" * 65)
print("MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

# ============================================================
# 10. SAVE COMPARISON REPORT
# ============================================================

REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_PATH = REPORT_DIR / "model_comparison.csv"

results_df.to_csv(
    REPORT_PATH,
    index=False,
)

print("\nModel comparison saved successfully.")
print("Report Location:", REPORT_PATH)