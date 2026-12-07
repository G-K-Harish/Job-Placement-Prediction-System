
# Job Placement Prediction System

A machine-learning project that analyses candidate information and predicts whether a candidate is classified as **Placed** or **Not Placed**. The project covers data-quality investigation, data cleaning, exploratory data analysis (EDA), feature engineering, classification modelling, model validation, feature-importance analysis, MySQL storage, and an interactive Streamlit application.

> **Target interpretation:** The model predicts the dataset's `status` label (`Placed` or `Not Placed`). The dataset does not contain independently verified job-offer acceptance, rejection, or dropout records. Therefore, this project predicts placement status rather than verified job-offer acceptance.

## Project Objectives

- Investigate dataset quality and identify inconsistencies.
- Clean and validate candidate records.
- Perform exploratory data analysis.
- Engineer academic, experience, and skills-match categories.
- Train and compare supervised classification models.
- Evaluate model performance and class imbalance.
- Analyse feature importance.
- Store the cleaned dataset in MySQL.
- Build an interactive Streamlit application for analytics and candidate predictions.

## Technology Stack

| Area | Technology |
|---|---|
| Programming | Python |
| Data manipulation | pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine learning | scikit-learn |
| Model persistence | joblib |
| Interactive application | Streamlit |
| Database | MySQL Community Server 8.0.46 |
| Database connectivity | SQLAlchemy, mysql-connector-python |
| Notebooks | Jupyter Notebook |

## Project Structure

```text
Job_Acceptance_Prediction/
|
|-- app/
|   |-- streamlit_app.py
|
|-- data/
|   |-- raw/
|   |   |-- HR_Job_Placement_Dataset.csv
|   |
|   |-- processed/
|       |-- HR_Job_Placement_Cleaned.csv
|       |-- HR_Job_Placement_Feature_Engineered.csv
|
|-- models/
|   |-- job_placement_pipeline.joblib
|
|-- notebooks/
|   |-- 01_data_understanding.ipynb
|   |-- 02_data_cleaning.ipynb
|   |-- 03_eda_feature_engineering.ipynb
|   |-- 04_model_training.ipynb
|
|-- reports/
|   |-- Analysis reports and CSV summaries
|   |-- figures/
|       |-- EDA and model visualisations
|
|-- scripts/
|   |-- load_to_mysql.py
|
|-- src/
|   |-- 21 Python source files covering the project workflow
|
|-- .gitattributes
|-- .gitignore
|-- requirements.txt
|-- README.md
```

## Dataset

The project uses the HR Job Placement dataset containing 51,500 records and 26 columns.

| Data quality measure | Result |
|---|---:|
| Original records | 51,500 |
| Original columns | 26 |
| Cleaned records | 50,000 |
| Cleaned columns | 26 |
| Records removed during duplicate cleaning | 1,500 |
| Missing cells after cleaning | 45,920 |

### Target Distribution

The target variable is `status`.

| Status | Records | Percentage |
|---|---:|---:|
| Not Placed | 34,870 | 69.74% |
| Placed | 15,130 | 30.26% |

Missing values are retained in the cleaned dataset and handled within the machine-learning preprocessing pipeline.

## Data Preparation and Feature Engineering

The workflow includes:

- Dataset inspection and data-quality auditing.
- Duplicate investigation and removal.
- Logical consistency checks.
- Missing-value analysis.
- Categorical data preparation.
- Numerical feature preprocessing.
- Academic performance categorisation.
- Experience categorisation.
- Skills-match categorisation.

The feature-engineered dataset contains five additional categorical features:

- `experience_category`
- `ssc_performance`
- `hsc_performance`
- `degree_performance`
- `skills_match_level`

## MySQL Integration

The cleaned dataset is stored in MySQL using SQLAlchemy and mysql-connector-python.

**Database:** `job_placement_db`

**Table:** `candidates`

The loading process includes:

1. Reading the cleaned CSV.
2. Connecting to MySQL.
3. Creating/replacing the destination table.
4. Inserting records in batches.
5. Verifying the inserted record count.
6. Inspecting sample records.

**Database verification:** 50,000 CSV records and 50,000 MySQL records.

### Run the Database Loader

```powershell
python scripts/load_to_mysql.py
```

The script prompts for database credentials. Do not store database passwords in source code or publish them in the repository.

## Machine Learning

The target variable is `status`, encoded as:

- Placed → 1
- Not Placed → 0

The modelling workflow uses a stratified 80:20 train-test split.

Preprocessing includes:

- Median imputation and standardisation for numerical features.
- Constant-value imputation and one-hot encoding for categorical features.
- A scikit-learn preprocessing and modelling pipeline.

The evaluated algorithms include:

- Logistic Regression
- Decision Tree
- Random Forest
- Class-balanced model experiments

### Selected Model: Balanced Random Forest

| Evaluation Metric | Test Result |
|---|---:|
| Accuracy | 89.53% |
| Precision | 81.32% |
| Recall | 84.90% |
| F1-score | 83.07% |
| ROC-AUC | 96.42% |

Five-fold cross-validation mean F1-score: **0.8349**.

The model also showed a training F1-score of 1.00, indicating a generalisation gap that should be considered when interpreting results.

### Feature Importance

The three leading aggregated features were:

1. `technical_score` — 25.46%
2. `years_of_experience` — 11.21%
3. `skills_match_percentage` — 8.46%

Feature importance represents the model's predictive contribution, not proof of causation.

## Streamlit Application

The project includes an interactive Streamlit application for placement analytics and candidate predictions.

### Run Locally

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start the application:

```powershell
python -m streamlit run app/streamlit_app.py
```

Open the local URL displayed in the terminal.

The trained model is stored at:

```text
models/job_placement_pipeline.joblib
```

## Notebooks and Source Code

The four notebooks cover:

1. Data understanding
2. Data cleaning
3. Exploratory data analysis and feature engineering
4. Model training

The `src/` directory contains the Python scripts used throughout the data investigation, cleaning, validation, EDA, feature engineering, model training, and evaluation workflow.

## Limitations

- The target represents the dataset's placement status, not independently verified job-offer acceptance.
- The dataset contains substantial missing values.
- The model exhibits a training-to-cross-validation performance gap.
- Model feature importance does not establish causal relationships.
- Predictions should be interpreted as estimates based on the dataset and model, not guaranteed placement outcomes.

## Reproducibility

Python dependencies are listed in `requirements.txt`.

The trained `.joblib` model is tracked using Git Large File Storage (Git LFS) because of its size.

To retrieve the model when cloning the repository, ensure Git LFS is installed and initialized before downloading LFS files.

```powershell
git lfs install
git lfs pull
```

## Author

**Harish G K**

- GitHub: https://github.com/G-K-Harish
- LinkedIn: https://www.linkedin.com/in/harish-gk
