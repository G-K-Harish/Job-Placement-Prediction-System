
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    make_scorer,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "HR_Job_Placement_Cleaned.csv"
)

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "status"
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

print("\nLoading cleaned dataset...")

df = pd.read_csv(DATA_PATH)

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' was not found.")

if df[TARGET].isna().any():
    raise ValueError("Target column contains missing values.")

expected_classes = {"Not Placed", "Placed"}
actual_classes = set(df[TARGET].unique())

if actual_classes != expected_classes:
    raise ValueError(
        f"Unexpected target classes: {actual_classes}"
    )

X = df.drop(columns=[TARGET])
y = df[TARGET]

print("Dataset shape:", df.shape)
print("\nTarget distribution:")
print(y.value_counts())


# --------------------------------------------------
# 3. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))


# --------------------------------------------------
# 4. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_features = X_train.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude="number"
).columns.tolist()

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
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ]
)


# --------------------------------------------------
# 5. DEFINE CANDIDATE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    ),

    "Logistic Regression Balanced": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=1,
    ),

    "Random Forest Balanced": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    ),

    "Random Forest Regularised": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    ),
}


# --------------------------------------------------
# 6. DEFINE CROSS-VALIDATION
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

scoring = {
    "f1": make_scorer(f1_score, pos_label="Placed"),
    "precision": make_scorer(
        precision_score,
        pos_label="Placed",
        zero_division=0,
    ),
    "recall": make_scorer(
        recall_score,
        pos_label="Placed",
        zero_division=0,
    ),
    "roc_auc": "roc_auc",
}


# --------------------------------------------------
# 7. RUN CROSS-VALIDATION
# --------------------------------------------------

results = []
pipelines = {}

print("\nStarting 5-fold cross-validation...")

for model_name, classifier in models.items():

    print(f"\nEvaluating: {model_name}")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
        error_score="raise",
    )

    row = {
        "Model": model_name,

        "Train F1 Mean": cv_results["train_f1"].mean(),
        "Validation F1 Mean": cv_results["test_f1"].mean(),
        "Validation F1 Std": cv_results["test_f1"].std(),

        "Validation Precision Mean":
            cv_results["test_precision"].mean(),

        "Validation Recall Mean":
            cv_results["test_recall"].mean(),

        "Validation ROC-AUC Mean":
            cv_results["test_roc_auc"].mean(),

        "F1 Generalisation Gap":
            (
                cv_results["train_f1"].mean()
                - cv_results["test_f1"].mean()
            ),
    }

    results.append(row)
    pipelines[model_name] = pipeline

    print(
        "Mean validation F1:",
        round(row["Validation F1 Mean"], 4),
    )

    print(
        "F1 generalisation gap:",
        round(row["F1 Generalisation Gap"], 4),
    )


# --------------------------------------------------
# 8. SAVE AND DISPLAY CV RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Validation F1 Mean",
    ascending=False,
)

results_path = REPORTS_DIR / "model_validation_cv.csv"

results_df.to_csv(results_path, index=False)

print("\nCROSS-VALIDATION COMPARISON")
print(results_df.to_string(index=False))

print("\nCV results saved to:", results_path)


# --------------------------------------------------
# 9. SELECT MODEL USING CV RESULTS
# --------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]
best_pipeline = pipelines[best_model_name]

print("\nSelected model based on mean CV F1:")
print(best_model_name)


# --------------------------------------------------
# 10. FIT SELECTED MODEL ON FULL TRAINING DATA
# --------------------------------------------------

print("\nFitting selected model on the training data...")

best_pipeline.fit(X_train, y_train)

# The test set is used only for this final evaluation.
y_pred = best_pipeline.predict(X_test)

classes = list(best_pipeline.named_steps["classifier"].classes_)
placed_index = classes.index("Placed")

y_probability = best_pipeline.predict_proba(X_test)[
    :, placed_index
]


# --------------------------------------------------
# 11. FINAL HOLDOUT EVALUATION
# --------------------------------------------------

final_f1 = f1_score(
    y_test,
    y_pred,
    pos_label="Placed",
)

final_precision = precision_score(
    y_test,
    y_pred,
    pos_label="Placed",
    zero_division=0,
)

final_recall = recall_score(
    y_test,
    y_pred,
    pos_label="Placed",
    zero_division=0,
)

final_roc_auc = roc_auc_score(
    (y_test == "Placed").astype(int),
    y_probability,
)

print("\nFINAL TEST-SET RESULTS")
print("----------------------")
print("Selected model:", best_model_name)
print("F1 Score:", round(final_f1, 4))
print("Precision:", round(final_precision, 4))
print("Recall:", round(final_recall, 4))
print("ROC-AUC:", round(final_roc_auc, 4))

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=["Not Placed", "Placed"],
    )
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=["Not Placed", "Placed"],
        zero_division=0,
    )
)

print("\nModel validation completed.")


# --------------------------------------------------
# 12. SAVE FINAL MODEL PIPELINE
# --------------------------------------------------

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "job_placement_pipeline.joblib"

joblib.dump(best_pipeline, MODEL_PATH)

print("\nFinal model pipeline saved successfully.")
print("Saved location:", MODEL_PATH)