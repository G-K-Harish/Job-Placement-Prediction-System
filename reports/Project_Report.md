# Job Placement Prediction System
## Final Project Report

### 1. Project Overview

The Job Placement Prediction System is a machine learning project that analyses candidate academic performance, technical skills, employment experience and job-related characteristics to predict placement status.

The project combines data cleaning, exploratory data analysis, feature engineering, machine learning, MySQL integration and an interactive Streamlit application.

### 2. Problem Statement

The project aims to:
- Analyse candidate information and placement outcomes.
- Identify factors associated with placement.
- Handle missing values, inconsistent data and duplicate records.
- Develop machine learning models to predict placement status.
- Present analytical findings through visualisations and an interactive application.

**Important dataset limitation:** The target variable records `Placed` and `Not Placed`. It does not independently establish whether a candidate accepted or rejected a job offer. Therefore, the model predicts placement status, not verified job-offer acceptance.

### 3. Dataset Description

| Description | Value |
|---|---:|
| Original records | 51,500 |
| Original columns | 26 |
| Cleaned records | 50,000 |
| Final columns | 26 |
| Input features | 25 |
| Target variable | status |

The dataset contains academic scores, technical and aptitude assessments, communication scores, skills match, certifications, experience, salary expectations, company tier and other employment-related attributes.

### 4. Data Cleaning and Preprocessing

The following activities were performed:
- Inspected dataset structure, data types and missing values.
- Investigated suspicious records and logical inconsistencies.
- Identified and removed 1,500 duplicate records after normalisation.
- Standardised and validated the cleaned dataset.
- Prepared numerical and categorical features for machine learning.

The cleaned dataset contains 50,000 records. Some missing values remain in the stored dataset and are handled within the machine learning preprocessing pipeline.

### 5. Exploratory Data Analysis

The analysis examined:
- Numerical feature distributions.
- Placement patterns across categorical variables.
- Academic performance and placement outcomes.
- Skills match and placement outcomes.
- Certification and internship relationships with placement.
- Company tier and competition level.
- Correlations among numerical variables.
- Technical, aptitude and communication assessment scores.

The target distribution was:

| Placement status | Candidates | Percentage |
|---|---:|---:|
| Not Placed | 34,870 | 69.74% |
| Placed | 15,130 | 30.26% |
| Total | 50,000 | 100% |

### 6. Feature Engineering

Five analytical features were created:

1. `experience_category`: Fresher, Junior and Experienced.
2. `ssc_performance`: Low, Medium and High.
3. `hsc_performance`: Low, Medium and High.
4. `degree_performance`: Low, Medium and High.
5. `skills_match_level`: Low, Medium and High.

The resulting feature-engineered dataset contains 50,000 records and 31 columns.

Placement rates were analysed across the engineered categories.

### 7. MySQL Integration

The cleaned dataset was stored in MySQL.

| Configuration | Value |
|---|---|
| Database | job_placement_db |
| Table | candidates |
| Database version | MySQL Community Server 8.0.46 |
| Records loaded | 50,000 |
| Columns | 26 |
| Loading method | SQLAlchemy |

The insertion was verified using record counts, table structure, sample records and target distribution checks.

### 8. Machine Learning

The target variable was `status`.

The modelling workflow included:
- Stratified 80:20 train-test split.
- 40,000 training records and 10,000 test records.
- Numerical median imputation and standard scaling.
- Categorical imputation and one-hot encoding.
- Scikit-learn ColumnTransformer and Pipeline.

The evaluated algorithms included:
- Logistic Regression
- Decision Tree
- Random Forest
- Class-balancing experiments

The selected model was a class-balanced Random Forest.

#### Model performance

| Metric | Result |
|---|---:|
| Cross-validation mean F1-score | 0.8349 |
| Test accuracy | 0.8953 |
| Test precision | 0.8132 |
| Test recall | 0.8490 |
| Test F1-score | 0.8307 |
| Test ROC-AUC | 0.9642 |

The model achieved strong test-set performance. However, its training F1-score of 1.0 compared with the cross-validation mean of 0.8349 indicates remaining overfitting. Further validation is necessary before any real-world deployment.

### 9. Feature Importance

The leading original input features by aggregated Random Forest importance were:

| Feature | Importance |
|---|---:|
| Technical score | 0.2546 |
| Years of experience | 0.1121 |
| Skills match percentage | 0.0846 |
| Expected CTC | 0.0601 |
| Job-role match | 0.0526 |

These values describe the model's use of input features. They do not establish causal relationships.

### 10. Streamlit Application

An interactive Streamlit application was developed and deployed.

It includes:
- Placement analytics dashboard.
- Candidate and placement visualisations.
- Academic performance analysis.
- Assessment-score analysis.
- Skills and certification analysis.
- Candidate information input form.
- Machine learning prediction interface.

KPIs that cannot be calculated reliably from the available dataset, including verified job acceptance, interview score and offer dropout rate, are displayed as unavailable rather than fabricated.

### 11. Conclusion

The project demonstrates an end-to-end machine learning workflow for analysing candidate placement outcomes.

It includes data preparation, exploratory analysis, feature engineering, model development, model evaluation, database integration and an interactive application.

The results show that candidate technical assessments, experience and skills-match information are important features used by the selected model.

The project also highlights the importance of data quality, appropriate evaluation and clearly communicating dataset limitations.

### 12. Limitations

- Placement status is not equivalent to verified job-offer acceptance.
- Some missing values remain in the cleaned dataset.
- The selected Random Forest shows a training-to-validation performance gap.
- Dataset-level patterns should not be interpreted as causal relationships.
- Model performance on this dataset does not guarantee performance on future candidates or other organisations.

### 13. Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- MySQL
- SQLAlchemy
- Streamlit
- Git and GitHub

### 14. Project Deliverables

- Python source code for data analysis and machine learning.
- Cleaned and feature-engineered datasets.
- Exploratory data analysis outputs.
- Machine learning pipeline and evaluation results.
- MySQL database integration.
- Interactive Streamlit application.
- Project documentation and notebooks.