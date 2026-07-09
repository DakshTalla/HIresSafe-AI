"""
dashboard.py

HireSafe AI — Streamlit dashboard entry point.

Provides four views (selected via the sidebar):
  1. Predict       — score a single job posting with SHAP explanation + PDF report
  2. Batch Scan     — upload a CSV and score many postings at once
  3. Insights (EDA) — dataset-level exploratory charts
  4. History        — past predictions stored in SQLite

Run with:  streamlit run run_app.py
"""

import sys
from pathlib import Path

# --- Import/package resolution bootstrap -----------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# -----------------------------------------------------------------------------

import pandas as pd
import plotly.express as px
import streamlit as st

css_path = Path(__file__).resolve().parent / "assets" / "styles.css"

st.write(f"DEBUG CSS PATH: {css_path}")

if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
else:
    st.error(f"CSS file not found: {css_path}")
from app.utils.helpers import (
    empty_job_posting_template,
    format_percentage,
    get_database,
    load_predictor,
    risk_badge_color,
)
from app.components.hero import show_hero
from app.utils.session import SessionStateManager
from src.config import Config
from src.data.eda import EDA
from src.data.loader import DataLoader
from src.explainability.shap_explainer import SHAPExplainer
from src.reports.pdf_generator import PDFReportGenerator
from app.components.hero import show_hero
from app.components.footer import show_footer
from app.components.metric_cards import show_metrics

# --- 1. Global Page Configuration & Inject Premium Dark Theme UI ---
st.set_page_config(
    page_title="HireSafe AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)
SessionStateManager.initialize()

# Inject custom CSS for premium Glassmorphism, layout styling, and SaaS look-and-feel
st.markdown("""
<style>
    /* Main Layout Tweaks & Background context */
    .stApp {
        background-color: #0B0F19;
        color: #E2E8F0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Global Typography Customizations */
    h1, h2, h3 {
        font-weight: 700 !important;
        letter-spacing: -0.025em !important;
        color: #F8FAFC !important;
    }
    
    /* Modern Custom Glassmorphism Container Card styling */
    .saas-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
    }
    
    /* Highlight Cards for Results */
    .result-card {
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.1);
        background: rgba(15, 23, 42, 0.6);
    }
    
    /* Custom Sidebar adjustments */
    section[data-testid="stSidebar"] {
        background-color: #030712 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Sidebar Metric overrides */
    div[data-testid="stSidebar"] div[data-testid="stMetricValue"] {
        font-size: 20px !important;
        font-weight: 600 !important;
    }
    
    /* Style input text areas & text inputs to match the ecosystem */
    div[data-baseweb="input"], div[data-baseweb="select"], textarea {
        background-color: rgba(15, 23, 42, 0.8) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: #F8FAFC !important;
        border-radius: 8px !important;
    }
    
    /* Overwrite secondary metrics styling for visual balance */
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.4);
        padding: 14px 18px;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }
    
    /* Custom divider line style */
    hr {
        border-color: rgba(255, 255, 255, 0.08) !important;
    }
</style>
""", unsafe_allow_html=True)


def render_sidebar() -> str:
    """Professional sidebar."""

    predictor = load_predictor()

    st.sidebar.image(
    "https://img.icons8.com/fluency/96/artificial-intelligence.png",
    width=80,
    )

    st.sidebar.markdown(
    "## HireSafe AI"
    )

    st.sidebar.caption(
    "Enterprise Fraud Detection Platform"
    )

    st.sidebar.divider()

    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        [
            "🏠 Predict",
            "📂 Batch Scan",
            "📊 Insights",
            "🕘 History",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")

    if predictor:

        metadata = predictor.metadata or {}

        st.sidebar.success("🟢 AI Model Online")

        c1, c2 = st.sidebar.columns(2)

        c1.metric(
            "ROC-AUC",
            f"{metadata.get('roc_auc',0):.3f}",
        )

        c2.metric(
            "F1",
            f"{metadata.get('f1_score',0):.3f}",
        )

        st.sidebar.metric(
            "Accuracy",
            f"{metadata.get('accuracy',0):.2%}",
        )

    else:

        st.sidebar.error("Model not loaded")

    mapping = {
        "🏠 Predict": "Predict",
        "📂 Batch Scan": "Batch Scan",
        "📊 Insights": "Insights",
        "🕘 History": "History",
    }

    return mapping[page]


def render_predict_page() -> None:
    """Professional prediction page."""

    st.title("🛡 Job Verification Engine")
    st.caption(
        "Analyze job postings using Machine Learning, NLP and Explainable AI."
    )

    predictor = load_predictor()

    if predictor is None:
        st.error("Model not found. Train the model first.")
        return

    template = empty_job_posting_template()

    with st.form("prediction_form", clear_on_submit=False):

        # ==========================================================
        # BASIC INFORMATION
        # ==========================================================

        with st.expander("📋 Basic Job Information", expanded=True):

            left, right = st.columns(2)

            with left:

                title = st.text_input(
                    "Job Title *",
                    placeholder="Senior Data Analyst",
                )

                location = st.text_input(
                    "Location",
                    placeholder="Mumbai",
                )

                salary_range = st.text_input(
                    "Salary Range",
                    placeholder="8-12 LPA",
                )

                employment_type = st.selectbox(
                    "Employment Type",
                    [
                        "Full-time",
                        "Part-time",
                        "Contract",
                        "Temporary",
                        "Other",
                    ],
                )

                required_experience = st.selectbox(
                    "Experience",
                    [
                        "Not Applicable",
                        "Internship",
                        "Entry level",
                        "Associate",
                        "Mid-Senior level",
                        "Director",
                        "Executive",
                    ],
                )

            with right:

                required_education = st.text_input(
                    "Education",
                    placeholder="Bachelor's Degree",
                )

                industry = st.text_input(
                    "Industry",
                    placeholder="Information Technology",
                )

                function = st.text_input(
                    "Job Function",
                    placeholder="Software Development",
                )

                st.markdown("### Structural Indicators")

                telecommuting = st.checkbox("Remote Job")

                has_company_logo = st.checkbox(
                    "Company Logo Available",
                    value=True,
                )

                has_questions = st.checkbox(
                    "Screening Questions Included"
                )

        # ==========================================================
        # TEXT CONTENT
        # ==========================================================

        with st.expander("📄 Job Description", expanded=True):

            company_profile = st.text_area(
                "Company Profile",
                height=120,
            )

            description = st.text_area(
                "Job Description *",
                height=220,
            )

            requirements = st.text_area(
                "Requirements",
                height=140,
            )

            benefits = st.text_area(
                "Benefits",
                height=120,
            )

        st.info(
            "💡 Detailed job descriptions generally improve prediction quality."
        )

        submitted = st.form_submit_button(
            "🚀 Analyze Job Posting",
            use_container_width=True,
            type="primary",
        )

    # ==========================================================
    # SHOW LAST RESULT
    # ==========================================================

    if not submitted:

        last_pred = SessionStateManager.get("last_prediction")
        last_factors = SessionStateManager.get("last_top_factors")
        last_posting = SessionStateManager.get("last_job_posting")

        if last_pred and last_factors and last_posting:
            render_prediction_result(
                last_pred,
                last_factors,
                last_posting,
            )

        return

    # ==========================================================
    # VALIDATION
    # ==========================================================

    if not title.strip():
        st.error("Job Title is required.")
        return

    if not description.strip():
        st.error("Job Description is required.")
        return

    # ==========================================================
    # BUILD INPUT
    # ==========================================================

    job_posting = {
        **template,
        "title": title,
        "location": location,
        "salary_range": salary_range or None,
        "company_profile": company_profile,
        "description": description,
        "requirements": requirements,
        "benefits": benefits,
        "telecommuting": int(telecommuting),
        "has_company_logo": int(has_company_logo),
        "has_questions": int(has_questions),
        "employment_type": employment_type,
        "required_experience": required_experience,
        "required_education": required_education or "Unknown",
        "industry": industry or "Unknown",
        "function": function or "Unknown",
    }

    # ==========================================================
    # AI ANALYSIS
    # ==========================================================

    progress = st.progress(0)

    with st.spinner(
     "🧠 AI model is analyzing the job posting..."
    ):
        progress.progress(20)

        prediction = predictor.predict(job_posting)

        progress.progress(55)

        X, feature_names = predictor.get_feature_vector(job_posting)

        progress.progress(80)

        top_factors = SHAPExplainer(
            predictor.model
        ).explain_instance(
            X,
            feature_names,
            top_n=10,
        )

        progress.progress(100)

    progress.empty()

    # ==========================================================
    # SAVE
    # ==========================================================

    SessionStateManager.set("last_prediction", prediction)
    SessionStateManager.set("last_job_posting", job_posting)
    SessionStateManager.set("last_top_factors", top_factors)
    SessionStateManager.set("last_pdf_path", None)

    get_database().insert_prediction(
        job_title=title,
        input_data=job_posting,
        fraud_probability=prediction["fraud_probability"],
        is_fraudulent=prediction["is_fraudulent"],
        risk_level=prediction["risk_level"],
        top_factors=top_factors,
    )

    render_prediction_result(
        prediction,
        top_factors,
        job_posting,
    )

def render_prediction_result(prediction: dict, top_factors: list, job_posting: dict) -> None:
    """Professional SaaS prediction result dashboard."""

    risk_level = prediction["risk_level"]
    fraud_probability = prediction["fraud_probability"]
    is_fraud = prediction["is_fraudulent"]

    color = risk_badge_color(risk_level)
    confidence = max(fraud_probability, 1 - fraud_probability)

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================================================
    # HEADER
    # ==========================================================

    if is_fraud:
        st.error("## 🚨 Fraudulent Job Detected")
    else:
        st.success("## ✅ Legitimate Job Posting")

    st.caption(
        "AI analysis completed successfully. Review the prediction, confidence score, feature importance and download the audit report."
    )

    st.divider()

    # ==========================================================
    # METRICS
    # ==========================================================

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Prediction",
            "Fraudulent" if is_fraud else "Legitimate",
        )

    with c2:
        st.metric(
            "Fraud Probability",
            format_percentage(fraud_probability),
        )

    with c3:
        st.metric(
            "Model Confidence",
            format_percentage(confidence),
        )

    with c4:

        if risk_level == "High":
            st.error("HIGH")

        elif risk_level == "Medium":
            st.warning("MEDIUM")

        else:
            st.success("LOW")

    st.divider()

    # ==========================================================
    # JOB SUMMARY
    # ==========================================================

    with st.expander("📄 Job Posting Summary", expanded=False):

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Job Title**")
            st.write(job_posting["title"])

            st.write("**Location**")
            st.write(job_posting["location"])

            st.write("**Employment Type**")
            st.write(job_posting["employment_type"])

            st.write("**Industry**")
            st.write(job_posting["industry"])

        with col2:
            st.write("**Experience**")
            st.write(job_posting["required_experience"])

            st.write("**Education**")
            st.write(job_posting["required_education"])

            st.write("**Function**")
            st.write(job_posting["function"])

            st.write("**Salary**")
            st.write(job_posting["salary_range"] or "Not Provided")

    st.divider()

    # ==========================================================
    # SHAP ANALYSIS
    # ==========================================================

    if top_factors:

        st.subheader("🧠 Explainable AI (SHAP)")

        st.caption(
            "These features contributed the most towards the model's decision."
        )

        factors_df = pd.DataFrame(top_factors)

        fig = px.bar(
            factors_df,
            x="impact",
            y="feature",
            orientation="h",
            color="direction",
            color_discrete_map={
                "Fraudulent": "#EF4444",
                "Legitimate": "#10B981",
            },
            labels={
                "impact": "Feature Impact",
                "feature": "",
            },
        )

        fig.update_layout(
            template="plotly_dark",
            height=520,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=40, b=20),
            legend_title="Direction",
            xaxis_title="SHAP Impact",
            yaxis_title="",
        )

        st.plotly_chart(fig, use_container_width=True)

        st.info(
            """
### Understanding SHAP

🔴 **Red bars** increased the fraud score.

🟢 **Green bars** decreased the fraud score.

Longer bars have a stronger influence on the prediction.
"""
        )

        # ------------------------------------------------------

        st.subheader("🔍 Top Risk Factors")

        top5 = (
            factors_df.sort_values("impact", ascending=False)
            .head(5)
            .reset_index(drop=True)
        )

        for i, row in top5.iterrows():

            if row["direction"] == "Fraudulent":
                st.error(
                    f"**{i+1}. {row['feature']}**  (+{row['impact']:.3f})"
                )
            else:
                st.success(
                    f"**{i+1}. {row['feature']}**  ({row['impact']:.3f})"
                )

    st.divider()

    # ==========================================================
    # PDF REPORT
    # ==========================================================

    st.subheader("📄 Audit Report")

    pdf_path = SessionStateManager.get("last_pdf_path")

    left, right = st.columns([1, 2])

    with left:

        if st.button(
            "Generate PDF Report",
            type="primary",
            use_container_width=True,
        ):

            pdf_path = PDFReportGenerator().generate(
                job_posting["title"],
                prediction,
                top_factors,
                job_posting=job_posting,
            )

            SessionStateManager.set("last_pdf_path", pdf_path)

            st.rerun()

    with right:

        if pdf_path and Path(pdf_path).exists():

            with open(pdf_path, "rb") as f:

                st.download_button(
                    "⬇ Download PDF Report",
                    data=f,
                    file_name=Path(pdf_path).name,
                    mime="application/pdf",
                    use_container_width=True,
                )

        else:

            st.caption(
                "Generate a professional audit report containing the prediction, confidence score and SHAP analysis."
            )

    st.balloons()

    st.success(
    "Prediction completed successfully."
    )

    st.success("✔ Analysis Completed Successfully")
def render_batch_scan_page() -> None:
    """Professional Batch Scanner."""

    st.title("📂 Batch Scan")

    st.caption(
        "Upload a CSV containing multiple job postings and let HireSafe AI analyze every posting automatically."
    )

    predictor = load_predictor()

    if predictor is None:
        st.warning("Train the model first.")
        return

    st.divider()

    uploaded = st.file_uploader(
        "Upload CSV File",
        type=["csv"],
    )

    if uploaded is None:

        st.info("""
### CSV Requirements

Your CSV should contain columns like:

• title

• description

• company_profile

• requirements

• benefits

• industry

• employment_type

etc.
""")

        return

    df = pd.read_csv(uploaded)

    st.success(f"Loaded **{len(df)}** job postings.")

    st.dataframe(df.head(), use_container_width=True)

    st.divider()

    if st.button(
        "🚀 Start Batch Analysis",
        type="primary",
        use_container_width=True,
    ):

        progress = st.progress(0)

        with st.spinner("Running AI predictions..."):

            progress.progress(20)

            results = predictor.predict_batch(df)

            progress.progress(100)

        progress.empty()

        st.success("Batch Analysis Completed Successfully.")

        st.divider()

        # =============================
        # Summary Metrics
        # =============================

        col1, col2, col3 = st.columns(3)

        fraud_count = int(results["is_fraudulent"].sum())

        legit_count = len(results) - fraud_count

        avg_probability = results["fraud_probability"].mean()

        col1.metric(
            "Total Jobs",
            len(results),
        )

        col2.metric(
            "Fraudulent",
            fraud_count,
        )

        col3.metric(
            "Average Fraud Score",
            f"{avg_probability:.2%}",
        )

        st.divider()

        st.subheader("Prediction Results")

        st.dataframe(
            results,
            use_container_width=True,
        )

        st.divider()

        # =============================
        # Pie Chart
        # =============================

        counts = results["risk_level"].value_counts().reset_index()

        counts.columns = ["Risk", "Count"]

        fig = px.pie(
            counts,
            names="Risk",
            values="Count",
            hole=0.45,
            color="Risk",
            color_discrete_map={
                "High": "#EF4444",
                "Medium": "#F59E0B",
                "Low": "#10B981",
            },
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.divider()

        st.download_button(
            "⬇ Download Results CSV",
            results.to_csv(index=False).encode(),
            "batch_results.csv",
            "text/csv",
            use_container_width=True,
        )
def render_insights_page() -> None:
    """Professional Analytics Dashboard."""

    st.title("📊 Dataset Insights")

    st.caption(
        "Explore statistics, fraud distribution and industry-wise analytics generated from the training dataset."
    )

    if not Config.RAW_DATA_PATH.exists():
        st.warning("Dataset not found.")
        return

    df = DataLoader(Config.RAW_DATA_PATH).load_data()

    eda = EDA(df)

    info = eda.basic_info()
    fraud_dist = eda.fraud_distribution()

    fraud = fraud_dist.get(1, 0)
    legit = fraud_dist.get(0, 0)

    st.divider()

    # ===================================================
    # KPI CARDS
    # ===================================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Jobs",
        f"{info['rows']:,}",
    )

    c2.metric(
        "Fraud Jobs",
        fraud,
    )

    c3.metric(
        "Legitimate Jobs",
        legit,
    )

    c4.metric(
        "Fraud Rate",
        f"{fraud/info['rows']:.2%}",
    )

    st.divider()

    # ===================================================
    # DONUT CHART
    # ===================================================

    left, right = st.columns([1, 1])

    with left:

        st.subheader("Fraud Distribution")

        pie = px.pie(
            names=["Legitimate", "Fraud"],
            values=[legit, fraud],
            hole=.55,
            color=["Legitimate", "Fraud"],
            color_discrete_map={
                "Legitimate": "#10B981",
                "Fraud": "#EF4444",
            },
        )

        st.plotly_chart(
            pie,
            use_container_width=True,
        )

    # ===================================================
    # INDUSTRY CHART
    # ===================================================

    with right:

        st.subheader("Fraud by Industry")

        industry = eda.fraud_rate_by_category("industry").head(10)

        fig = px.bar(
            industry,
            x="fraud_rate",
            y="industry",
            orientation="h",
            color="fraud_rate",
            color_continuous_scale="Reds",
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            height=450,
            template="plotly_dark",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    st.divider()

    # ===================================================
    # EMPLOYMENT TYPE
    # ===================================================

    employment = eda.fraud_rate_by_category(
        "employment_type"
    )

    fig = px.bar(
        employment,
        x="employment_type",
        y="fraud_rate",
        color="fraud_rate",
        color_continuous_scale="Blues",
    )

    fig.update_layout(
        template="plotly_dark",
        height=450,
    )

    st.subheader("Employment Type Analysis")

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.divider()

    # ===================================================
    # TEXT ANALYSIS
    # ===================================================

    st.subheader("Text Statistics")

    summary = eda.text_length_summary()

    st.dataframe(
        summary,
        use_container_width=True,
    )

    st.info(
        """
Longer and well-structured job descriptions generally indicate more legitimate postings,
while many fraudulent postings contain shorter or repetitive text.
"""
    )
def render_history_page() -> None:
    """Professional History Dashboard."""

    st.title("🕘 Prediction History")

    st.caption(
        "Review every prediction made by HireSafe AI with filtering, statistics and export options."
    )

    db = get_database()

    records = db.fetch_all(limit=500)

    if not records:
        st.info("No prediction history available.")
        return

    history = pd.DataFrame(records)

    st.divider()

    # =========================================================
    # KPI CARDS
    # =========================================================

    total_predictions = len(history)

    fraud_predictions = int(history["is_fraudulent"].sum())

    legitimate = total_predictions - fraud_predictions

    avg_probability = history["fraud_probability"].mean()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Predictions",
        total_predictions,
    )

    c2.metric(
        "Fraud Detected",
        fraud_predictions,
    )

    c3.metric(
        "Legitimate",
        legitimate,
    )

    c4.metric(
        "Average Fraud Score",
        f"{avg_probability:.2%}",
    )

    st.divider()

    # =========================================================
    # SEARCH
    # =========================================================

    keyword = st.text_input(
        "🔍 Search Job Title",
        placeholder="Example: Data Scientist",
    )

    if keyword:

        history = history[
            history["job_title"]
            .str.contains(keyword, case=False, na=False)
        ]

    # =========================================================
    # FILTER
    # =========================================================

    risk = st.selectbox(
        "Filter by Risk",
        [
            "All",
            "High",
            "Medium",
            "Low",
        ],
    )

    if risk != "All":
        history = history[
            history["risk_level"] == risk
        ]

    st.divider()

    st.subheader("Prediction Records")

    st.dataframe(
        history[
            [
                "created_at",
                "job_title",
                "fraud_probability",
                "risk_level",
            ]
        ],
        use_container_width=True,
    )

    st.divider()

    # =========================================================
    # PIE CHART
    # =========================================================

    st.subheader("Risk Distribution")

    counts = history["risk_level"].value_counts().reset_index()

    counts.columns = ["Risk", "Count"]

    fig = px.pie(
        counts,
        names="Risk",
        values="Count",
        hole=.45,
        color="Risk",
        color_discrete_map={
            "High": "#EF4444",
            "Medium": "#F59E0B",
            "Low": "#10B981",
        },
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.divider()

    # =========================================================
    # EXPORT
    # =========================================================

    st.download_button(
        "⬇ Download History CSV",
        history.to_csv(index=False).encode("utf-8"),
        file_name="prediction_history.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.divider()

    # =========================================================
    # DELETE
    # =========================================================

    with st.expander("⚠ Danger Zone"):

        st.warning(
            "This will permanently delete every prediction stored in the database."
        )

        if st.button(
            "🗑 Delete All History",
            type="primary",
            use_container_width=True,
        ):

            db.delete_all()

            st.success("History Deleted Successfully.")

            st.rerun()

def main() -> None:
    """Render the selected dashboard page."""

    show_hero()

    predictor = load_predictor()

    if predictor:
        metadata = predictor.metadata or {}

        show_metrics(
            metadata.get("accuracy", "96%"),
            metadata.get("roc_auc", "98%"),
            metadata.get("f1_score", "67%"),
        )

    page = render_sidebar()

    {
        "Predict": render_predict_page,
        "Batch Scan": render_batch_scan_page,
        "Insights": render_insights_page,
        "History": render_history_page,
    }[page]()

    show_footer()


if __name__ == "__main__":
    main()