
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "job_placement_pipeline.joblib"
)

st.set_page_config(
    page_title="Job Placement Prediction System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(
        "Trained model not found. "
        "Please execute src/11_model_validation.py first."
    )
    st.stop()

try:
    model = load_model()

except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()


# Expected input columns from the fitted pipeline
EXPECTED_FEATURES = list(model.feature_names_in_)

# Verify the model has the expected number of input features
if len(EXPECTED_FEATURES) != 25:
    st.error(
        f"Expected 25 model features, "
        f"but found {len(EXPECTED_FEATURES)}."
    )
    st.stop()


# ============================================================
# 3. APPLICATION HEADER
# ============================================================

st.title("🎯 Job Placement Prediction System")

st.markdown(
    """
    An educational machine learning application that estimates
    placement outcomes using candidate academic, technical,
    and employment information.
    """
)

st.info(
    """
    **Important:** This application provides model-based estimates.
    It does not guarantee placement or determine a candidate's
    actual employability. Predictions should not be used as the
    sole basis for recruitment or placement decisions.
    """
)


# ============================================================
# 3A. GUVI ANALYTICS DASHBOARD
# ============================================================

st.header("📊 Placement Analytics Dashboard")

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "HR_Job_Placement_Cleaned.csv"
)

@st.cache_data
def load_dashboard_data(path_string):
    return pd.read_csv(path_string)

if DATA_PATH.exists():
    try:
        dashboard_df = load_dashboard_data(str(DATA_PATH))

        required_dashboard_columns = {
            "status",
            "skills_match_percentage",
            "technical_score",
            "aptitude_score",
            "communication_score",
            "company_tier",
            "years_of_experience",
            "certifications_count",
            "competition_level",
            "ssc_percentage",
            "hsc_percentage",
            "degree_percentage",
        }

        missing_dashboard_columns = (
            required_dashboard_columns - set(dashboard_df.columns)
        )

        if missing_dashboard_columns:
            st.warning(
                "The dashboard dataset is missing required columns: "
                + ", ".join(sorted(missing_dashboard_columns))
            )
        else:
            total_candidates = len(dashboard_df)
            placed_count = int(
                (dashboard_df["status"] == "Placed").sum()
            )
            placement_rate = (
                placed_count / total_candidates * 100
                if total_candidates else 0
            )
            average_skills_match = dashboard_df[
                "skills_match_percentage"
            ].mean()

            # The GUVI brief maps Placed to Job Accepted.
            # The source dataset records placement status only; it
            # does not independently confirm formal offer acceptance.
            job_acceptance_proxy = placement_rate

            kpi_columns = st.columns(4)

            kpi_columns[0].metric(
                "Total Candidates",
                f"{total_candidates:,}",
            )
            kpi_columns[1].metric(
                "Placement Rate",
                f"{placement_rate:.2f}%",
            )
            kpi_columns[2].metric(
                "Job Acceptance Rate*",
                f"{job_acceptance_proxy:.2f}%",
            )
            kpi_columns[3].metric(
                "Average Interview Score",
                "N/A",
                help=(
                    "The dataset has technical, aptitude and communication "
                    "scores, but no explicit interview_score field."
                ),
            )

            kpi_columns_2 = st.columns(3)

            kpi_columns_2[0].metric(
                "Average Skills Match",
                (
                    f"{average_skills_match:.2f}%"
                    if pd.notna(average_skills_match)
                    else "N/A"
                ),
            )
            kpi_columns_2[1].metric(
                "Offer Dropout Rate",
                "N/A",
                help=(
                    "The dataset does not contain offer-issued, "
                    "offer-accepted or offer-declined fields."
                ),
            )
            kpi_columns_2[2].metric(
                "High-Risk Candidate Percentage",
                "N/A",
                help=(
                    "The project brief does not define a high-risk "
                    "threshold, and the dataset has no risk label."
                ),
            )

            st.caption(
                "*Job Acceptance Rate is shown as a proxy using the "
                "project brief's Placed = Job Accepted mapping. The "
                "dataset does not independently record offer acceptance."
            )

            st.info(
                "Interview score, offer dropout and high-risk percentage "
                "cannot be calculated faithfully from the supplied dataset. "
                "They are shown as N/A rather than being fabricated or "
                "relabelled using unrelated fields."
            )

            st.divider()
            st.subheader("Candidate and Placement Analysis")

            # Convert the target into a numeric indicator for rate charts.
            analysis_df = dashboard_df.copy()
            analysis_df["placed_flag"] = (
                analysis_df["status"] == "Placed"
            ).astype(int)

            left_chart, right_chart = st.columns(2)

            with left_chart:
                st.markdown("**Placement Outcome Distribution**")
                outcome_counts = (
                    analysis_df["status"]
                    .value_counts()
                    .reindex(["Placed", "Not Placed"], fill_value=0)
                )
                st.bar_chart(outcome_counts)

            with right_chart:
                st.markdown("**Placement Rate by Company Tier**")
                company_rates = (
                    analysis_df.groupby("company_tier")["placed_flag"]
                    .mean()
                    .mul(100)
                    .sort_index()
                    .rename("Placement Rate (%)")
                )
                st.bar_chart(company_rates)

            left_chart, right_chart = st.columns(2)

            with left_chart:
                st.markdown("**Experience vs Placement Rate**")
                analysis_df["experience_category_dashboard"] = pd.cut(
                    analysis_df["years_of_experience"],
                    bins=[-1, 0, 2, float("inf")],
                    labels=["Fresher", "Junior", "Experienced"],
                )
                experience_rates = (
                    analysis_df
                    .groupby(
                        "experience_category_dashboard",
                        observed=False,
                    )["placed_flag"]
                    .mean()
                    .mul(100)
                    .rename("Placement Rate (%)")
                )
                st.bar_chart(experience_rates)

            with right_chart:
                st.markdown("**Placement Rate by Competition Level**")
                competition_rates = (
                    analysis_df.groupby("competition_level")["placed_flag"]
                    .mean()
                    .mul(100)
                    .rename("Placement Rate (%)")
                )
                st.bar_chart(competition_rates)

            left_chart, right_chart = st.columns(2)

            with left_chart:
                st.markdown("**Skills Match vs Placement Rate**")
                analysis_df["skills_match_band"] = pd.cut(
                    analysis_df["skills_match_percentage"],
                    bins=[-0.001, 50, 75, 100.001],
                    labels=["Low (<50%)", "Medium (50–<75%)", "High (75–100%)"],
                    right=False,
                    include_lowest=True,
                )
                skills_rates = (
                    analysis_df
                    .groupby("skills_match_band", observed=False)["placed_flag"]
                    .mean()
                    .mul(100)
                    .rename("Placement Rate (%)")
                )
                st.bar_chart(skills_rates)

            with right_chart:
                st.markdown("**Certification Count vs Placement Rate**")
                certification_rates = (
                    analysis_df.groupby("certifications_count")["placed_flag"]
                    .mean()
                    .mul(100)
                    .rename("Placement Rate (%)")
                )
                st.bar_chart(certification_rates)

            # No explicit interview_score field exists in this dataset.
            # Use the three recorded assessment fields as transparent proxies.
            st.subheader("Assessment Performance Analysis")
            assessment_columns = [
                "technical_score",
                "aptitude_score",
                "communication_score",
            ]
            analysis_df["assessment_score_proxy"] = (
                analysis_df[assessment_columns].mean(axis=1)
            )

            assessment_by_status = (
                analysis_df.groupby("status")[
                    "assessment_score_proxy"
                ]
                .mean()
                .rename("Average Assessment Score (Proxy)")
            )
            st.markdown(
                "**Average technical, aptitude and communication score "
                "by placement status**"
            )
            st.bar_chart(assessment_by_status)
            st.caption(
                "This is an assessment-score proxy, not an interview score. "
                "The source dataset contains no explicit interview_score field."
            )

            st.subheader("Academic Scores vs Placement")

            academic_columns = st.columns(3)
            for column, score_column, display_name in zip(
                academic_columns,
                [
                    "ssc_percentage",
                    "hsc_percentage",
                    "degree_percentage",
                ],
                ["SSC", "HSC", "Degree"],
            ):
                with column:
                    st.markdown(f"**{display_name} Placement Rate**")
                    score_data = analysis_df[
                        [score_column, "placed_flag"]
                    ].dropna()

                    if not score_data.empty:
                        score_data["Score Band"] = pd.cut(
                            score_data[score_column],
                            bins=[-0.001, 60, 75, 100.001],
                            labels=["Low (<60)", "Medium (60–<75)", "High (75+)"],
                            right=False,
                            include_lowest=True,
                        )
                        score_rates = (
                            score_data.groupby(
                                "Score Band",
                                observed=False,
                            )["placed_flag"]
                            .mean()
                            .mul(100)
                            .rename("Placement Rate (%)")
                        )
                        st.bar_chart(score_rates)
                    else:
                        st.caption("No non-missing values available.")

            st.caption(
                "Placement rates describe associations in this dataset; "
                "they do not establish causation."
            )

    except Exception as error:
        st.error(f"Unable to load dashboard data: {error}")
else:
    st.warning(
        "Dashboard dataset not found. Expected file: "
        "data/processed/HR_Job_Placement_Cleaned.csv"
    )

st.divider()

st.divider()


# ============================================================
# 4. CANDIDATE INPUT FORM
# ============================================================

with st.form("candidate_information_form"):

    # --------------------------------------------------------
    # SECTION 1: PERSONAL INFORMATION
    # --------------------------------------------------------

    st.header("1. Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        age_years = st.number_input(
            "Age (Years)",
            min_value=21,
            max_value=34,
            value=25,
            step=1,
            help="The observed age range in the training dataset is 21–34."
        )

    with col2:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male"],
        )

    with col3:
        relocation_willingness = st.selectbox(
            "Relocation Willingness",
            ["Not Willing", "Willing"],
        )

    st.divider()


    # --------------------------------------------------------
    # SECTION 2: ACADEMIC INFORMATION
    # --------------------------------------------------------

    st.header("2. Academic Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        ssc_percentage = st.number_input(
            "SSC Percentage",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=0.1,
        )

    with col2:
        hsc_percentage = st.number_input(
            "HSC Percentage",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=0.1,
        )

    with col3:
        degree_percentage = st.number_input(
            "Degree Percentage",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=0.1,
        )

    degree_specialization = st.selectbox(
        "Degree Specialization",
        [
            "Computer Science",
            "Electronics",
            "Information Technology",
            "Mechanical",
            "Others",
        ],
    )

    st.divider()


    # --------------------------------------------------------
    # SECTION 3: TECHNICAL ASSESSMENT
    # --------------------------------------------------------

    st.header("3. Technical Assessment")

    col1, col2 = st.columns(2)

    with col1:
        technical_score = st.number_input(
            "Technical Score",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=0.1,
        )

        aptitude_score = st.number_input(
            "Aptitude Score",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=0.1,
        )

    with col2:
        communication_score = st.number_input(
            "Communication Score",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=0.1,
        )

        skills_match_percentage = st.number_input(
            "Skills Match Percentage",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=0.1,
        )

    certifications_count = st.selectbox(
        "Number of Certifications",
        list(range(9)),
        help="Observed values in the training dataset: 0–8."
    )

    internship_experience = st.selectbox(
        "Internship Experience",
        ["No", "Yes"],
    )

    st.divider()


    # --------------------------------------------------------
    # SECTION 4: EXPERIENCE AND CAREER INFORMATION
    # --------------------------------------------------------

    st.header("4. Experience and Career Information")

    col1, col2 = st.columns(2)

    with col1:
        years_of_experience = st.selectbox(
            "Years of Experience",
            [0, 1, 2, 3, 4, 5],
            help="Observed values in the training dataset: 0–5."
        )

        career_switch_willingness = st.selectbox(
            "Career Switch Willingness",
            ["Not Willing", "Willing"],
        )

        relevant_experience = st.selectbox(
            "Relevant Experience",
            ["Not Relevant", "Relevant"],
        )

    with col2:
        previous_ctc_lpa = st.number_input(
            "Previous CTC (LPA)",
            min_value=0.0,
            value=0.0,
            step=0.5,
        )

        expected_ctc_lpa = st.number_input(
            "Expected CTC (LPA)",
            min_value=0.0,
            value=4.0,
            step=0.5,
        )

        employment_gap_months = st.selectbox(
            "Employment Gap (Months)",
            [0, 3, 6, 12, 18],
            help="Observed values in the training dataset."
        )

    st.divider()


    # --------------------------------------------------------
    # SECTION 5: JOB AND COMPANY INFORMATION
    # --------------------------------------------------------

    st.header("5. Job and Company Information")

    col1, col2 = st.columns(2)

    with col1:
        company_tier = st.selectbox(
            "Company Tier",
            ["Tier 1", "Tier 2", "Tier 3"],
        )

        job_role_match = st.selectbox(
            "Job Role Match",
            ["Matched", "Not Matched"],
        )

        competition_level = st.selectbox(
            "Competition Level",
            ["High", "Low", "Medium"],
        )

    with col2:
        bond_requirement = st.selectbox(
            "Bond Requirement",
            ["Not Required", "Required"],
        )

        notice_period_days = st.selectbox(
            "Notice Period (Days)",
            [0, 15, 30, 60, 90],
            help="Observed values in the training dataset."
        )

        layoff_history = st.selectbox(
            "Layoff History",
            ["No", "Yes"],
        )

    st.divider()

    # --------------------------------------------------------
    # FORM SUBMISSION
    # --------------------------------------------------------

    submitted = st.form_submit_button(
        "🎯 Predict Placement Outcome",
        use_container_width=True,
    )


# ============================================================
# 5. PREDICTION
# ============================================================

if submitted:

    # --------------------------------------------------------
    # BUILD INPUT DATAFRAME
    # --------------------------------------------------------

    input_data = pd.DataFrame(
        [
            {
                "age_years": age_years,
                "gender": gender,
                "ssc_percentage": ssc_percentage,
                "hsc_percentage": hsc_percentage,
                "degree_percentage": degree_percentage,
                "degree_specialization": degree_specialization,
                "technical_score": technical_score,
                "aptitude_score": aptitude_score,
                "communication_score": communication_score,
                "skills_match_percentage": skills_match_percentage,
                "certifications_count": certifications_count,
                "internship_experience": internship_experience,
                "years_of_experience": years_of_experience,
                "career_switch_willingness": career_switch_willingness,
                "relevant_experience": relevant_experience,
                "previous_ctc_lpa": previous_ctc_lpa,
                "expected_ctc_lpa": expected_ctc_lpa,
                "company_tier": company_tier,
                "job_role_match": job_role_match,
                "competition_level": competition_level,
                "bond_requirement": bond_requirement,
                "notice_period_days": notice_period_days,
                "layoff_history": layoff_history,
                "employment_gap_months": employment_gap_months,
                "relocation_willingness": relocation_willingness,
            }
        ]
    )

    # --------------------------------------------------------
    # VERIFY INPUT FEATURES
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in EXPECTED_FEATURES
        if feature not in input_data.columns
    ]

    extra_features = [
        feature
        for feature in input_data.columns
        if feature not in EXPECTED_FEATURES
    ]

    if missing_features or extra_features:

        st.error("Input feature validation failed.")

        if missing_features:
            st.write("Missing features:", missing_features)

        if extra_features:
            st.write("Unexpected features:", extra_features)

        st.stop()

    # Maintain exactly the feature order used during training
    input_data = input_data[EXPECTED_FEATURES]

    # --------------------------------------------------------
    # GENERATE PREDICTION
    # --------------------------------------------------------

    try:
        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)

        placed_index = classes.index("Placed")
        not_placed_index = classes.index("Not Placed")

        placed_probability = probabilities[placed_index]
        not_placed_probability = probabilities[not_placed_index]

    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.stop()

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    st.divider()

    st.header("6. Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Predicted Placement Outcome",
            value=prediction,
        )

    with col2:
        st.metric(
            label="Model-Estimated Placement Probability",
            value=f"{placed_probability * 100:.2f}%",
        )

    if prediction == "Placed":
        st.success(
            "The model predicts the Placed category."
        )

    else:
        st.warning(
            "The model predicts the Not Placed category."
        )

    # --------------------------------------------------------
    # PROBABILITY DISTRIBUTION
    # --------------------------------------------------------

    st.subheader("Model Probability Distribution")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Placed**")

        st.progress(float(placed_probability))

        st.write(f"{placed_probability * 100:.2f}%")

    with col2:
        st.write("**Not Placed**")

        st.progress(float(not_placed_probability))

        st.write(f"{not_placed_probability * 100:.2f}%")

    st.caption(
        """
        These probabilities are outputs from the trained model.
        They have not necessarily been calibrated and should not
        be interpreted as guaranteed real-world placement chances.
        """
    )

    # --------------------------------------------------------
    # CANDIDATE INPUT SUMMARY
    # --------------------------------------------------------

    with st.expander("View Submitted Candidate Information"):

        st.dataframe(
            input_data,
            use_container_width=True,
        )

    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    with st.expander("About This Prediction"):

        st.markdown(
            """
            - Model: Random Forest with balanced class weights.
            - Validation: Five-fold stratified cross-validation.
            - Training/testing split: 80% / 20%.
            - Final test F1 score: 83.07%.
            - Final test ROC-AUC: 96.42%.

            The reported evaluation metrics describe performance
            on the project's held-out test dataset. They do not
            guarantee equivalent performance on new populations.
            """
        )


# ============================================================
# 6. FOOTER
# ============================================================

st.divider()

st.caption(
    "Job Placement Prediction System | "
    "Educational Machine Learning Project"
)
