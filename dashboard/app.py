"""
Early Warning Student Academic Performance Advisor Dashboard.

Interactive decision-support prototype built with Streamlit for university
academic advisors, student success teams, and education administrators.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"

st.set_page_config(
    page_title="Early Warning Student Success Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for styling
st.markdown(
    """
    <style>
    .main-metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 16px;
        border-left: 5px solid #2980b9;
        margin-bottom: 12px;
    }
    .risk-high {
        color: #c0392b;
        font-weight: bold;
    }
    .risk-low {
        color: #27ae60;
        font-weight: bold;
    }
    .risk-med {
        color: #f39c12;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_stage_data(stage: str) -> pd.DataFrame:
    path = PROCESSED_DATA_DIR / f"cutoff_{stage}.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_resource
def load_stage_model(stage: str):
    path = MODELS_DIR / f"best_model_{stage}.joblib"
    if path.exists():
        return joblib.load(path)
    return None


@st.cache_data
def load_evaluation_tables():
    prospective_path = TABLES_DIR / "prospective_holdout_results.csv"
    fairness_path = TABLES_DIR / "fairness_audit_results.csv"

    def read_optional_csv(path: Path) -> pd.DataFrame:
        if not path.is_file() or path.stat().st_size == 0:
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    prospective = read_optional_csv(prospective_path)
    fairness = read_optional_csv(fairness_path)

    # Keep the performance view working if its CSV was omitted or is empty.
    # The model evaluation JSON is included with the trained model artifacts.
    if prospective.empty:
        results_path = MODELS_DIR / "evaluation_results.json"
        if results_path.is_file() and results_path.stat().st_size > 0:
            try:
                results = json.loads(results_path.read_text(encoding="utf-8"))
                prospective = pd.DataFrame(results.get("prospective_results", []))
            except (OSError, json.JSONDecodeError, TypeError):
                prospective = pd.DataFrame()

    return prospective, fairness


@st.cache_data(show_spinner="Calculating T2 fairness metrics…")
def calculate_fairness_metrics() -> pd.DataFrame:
    """Calculate subgroup metrics from the saved T2 holdout data and model."""
    stage_data = load_stage_data("T2")
    model = load_stage_model("T2")
    required = {"year", "target_at_risk", "gender", "disability", "imd_band"}
    if stage_data.empty or model is None or not required.issubset(stage_data.columns):
        return pd.DataFrame()

    holdout = stage_data[stage_data["year"] == 2014].copy()
    if holdout.empty:
        return pd.DataFrame()

    holdout["_y_true"] = holdout["target_at_risk"].astype(int)
    holdout["_y_pred"] = np.asarray(model.predict(holdout), dtype=int)
    records = []

    for attribute in ["gender", "disability", "imd_band"]:
        for subgroup, group in holdout.groupby(attribute, dropna=False):
            y_true = group["_y_true"].to_numpy()
            y_pred = group["_y_pred"].to_numpy()
            positives = y_true == 1
            negatives = y_true == 0
            predicted_positive = y_pred == 1
            tp = int(np.sum(positives & predicted_positive))
            fp = int(np.sum(negatives & predicted_positive))
            tn = int(np.sum(negatives & (y_pred == 0)))
            n = len(group)

            records.append({
                "protected_attribute": attribute,
                "subgroup": str(subgroup),
                "sample_size": n,
                "actual_at_risk_rate": float(np.mean(y_true)),
                "selection_rate": float(np.mean(y_pred)),
                "recall_equal_opportunity": tp / int(positives.sum()) if positives.any() else 0.0,
                "precision": tp / int(predicted_positive.sum()) if predicted_positive.any() else 0.0,
                "false_positive_rate": fp / int(negatives.sum()) if negatives.any() else 0.0,
                "accuracy": float(np.mean(y_true == y_pred)),
            })

    return pd.DataFrame(records)


# App Header
st.title("🎓 Early Warning & Academic Performance Advisory System")
st.caption(
    "Open University Learning Analytics Dataset (OULAD) — Leakage-Free Temporal Early Prediction Benchmark"
)

# Sidebar Controls
st.sidebar.header("⚙️ Configuration")
selected_stage = st.sidebar.selectbox(
    "Operational Checkpoint Horizon:",
    options=["T0", "T1", "T2", "T3"],
    format_func=lambda x: {
        "T0": "T0: Day 0 (Pre-Course Enrollment)",
        "T1": "T1: Day 30 (Week 4 / Early Warning)",
        "T2": "T2: Day 60 (Week 8 / Mid-Quarter)",
        "T3": "T3: Day 90 (Week 13 / Midterm)",
    }[x],
    index=2,  # Default to T2 (Day 60)
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Course:** AI in Business and Society  
    **Institution:** Constructor University  
    **Authors:** Neha Barthwal & Nilesh Vatsyayan  
    """
)

# Main Navigation Tabs
tab_overview, tab_student, tab_simulator, tab_fairness = st.tabs([
    "📈 Horizon Performance & Attrition",
    "🔍 Student Diagnostic & Early Warning",
    "🧪 What-If Advisor Intervention",
    "⚖️ Algorithmic Fairness & Societal Impact",
])

# -------------------------------------------------------------
# TAB 1: Horizon Performance & Attrition
# -------------------------------------------------------------
with tab_overview:
    st.subheader("Predictive Value of Temporal Horizons")
    st.markdown(
        """
        This view illustrates how model discriminative power evolves as students progress through the course,
        benchmarked strictly against the pre-course baseline and administrative heuristics.
        """
    )

    prospective_df, _ = load_evaluation_tables()

    col1, col2, col3, col4 = st.columns(4)
    lightgbm_by_stage = {}
    if {"cutoff_stage", "model_name", "roc_auc", "recall_at_risk"}.issubset(prospective_df.columns):
        for stage in ["T0", "T1", "T2", "T3"]:
            matches = prospective_df[
                (prospective_df["cutoff_stage"] == stage)
                & (prospective_df["model_name"] == "LightGBM")
            ]
            if not matches.empty:
                lightgbm_by_stage[stage] = matches.iloc[0]

    if len(lightgbm_by_stage) == 4:
        lgbm_t0 = lightgbm_by_stage["T0"]
        lgbm_t1 = lightgbm_by_stage["T1"]
        lgbm_t2 = lightgbm_by_stage["T2"]
        lgbm_t3 = lightgbm_by_stage["T3"]

        with col1:
            st.metric("T0 (Day 0) ROC-AUC", f"{lgbm_t0['roc_auc']:.3f}", f"Recall: {lgbm_t0['recall_at_risk']:.1%}")
        with col2:
            st.metric("T1 (Day 30) ROC-AUC", f"{lgbm_t1['roc_auc']:.3f}", f"+{lgbm_t1['roc_auc'] - lgbm_t0['roc_auc']:.3f}")
        with col3:
            st.metric("T2 (Day 60) ROC-AUC", f"{lgbm_t2['roc_auc']:.3f}", f"+{lgbm_t2['roc_auc'] - lgbm_t1['roc_auc']:.3f}")
        with col4:
            st.metric("T3 (Day 90) ROC-AUC", f"{lgbm_t3['roc_auc']:.3f}", f"+{lgbm_t3['roc_auc'] - lgbm_t2['roc_auc']:.3f}")

    col_chart1, col_chart2 = st.columns([3, 2])
    with col_chart1:
        perf_fig_path = FIGURES_DIR / "performance_progression.png"
        if perf_fig_path.is_file() and perf_fig_path.stat().st_size > 0:
            st.image(str(perf_fig_path), caption="ROC-AUC Progression across Out-of-Time Test Set (2014 Cohorts)", width="stretch")
        elif {"cutoff_stage", "model_name", "roc_auc"}.issubset(prospective_df.columns):
            chart_data = prospective_df.pivot_table(
                index="cutoff_stage", columns="model_name", values="roc_auc", aggfunc="mean"
            ).reindex(["T0", "T1", "T2", "T3"])
            if not chart_data.empty:
                st.line_chart(chart_data)
            else:
                st.info("Performance chart data is not available.")
        else:
            st.info("Performance chart data is not available.")

    with col_chart2:
        st.markdown("#### Model Comparison Table (Out-of-Time Test)")
        if not prospective_df.empty and {
            "cutoff_stage", "model_name", "roc_auc", "pr_auc",
            "recall_at_risk", "precision_at_risk", "f1_at_risk",
        }.issubset(prospective_df.columns):
            stage_table = prospective_df[prospective_df["cutoff_stage"] == selected_stage][
                ["model_name", "roc_auc", "pr_auc", "recall_at_risk", "precision_at_risk", "f1_at_risk"]
            ].sort_values(by="roc_auc", ascending=False)
            st.dataframe(stage_table, width="stretch", hide_index=True)

        st.info(
            f"**Key Finding at {selected_stage}:** Behavioral interactions in VLE and assessment timeliness provide a "
            f"substantial leap in discriminative recall over static pre-course demographic profiles."
        )

# -------------------------------------------------------------
# TAB 2: Student Diagnostic & Early Warning
# -------------------------------------------------------------
with tab_student:
    st.subheader(f"Student-Level Risk Assessment at Cutoff {selected_stage}")

    stage_data = load_stage_data(selected_stage)
    model = load_stage_model(selected_stage)

    if stage_data.empty or model is None:
        st.error(f"Data or model not found for stage {selected_stage}.")
    else:
        # Filtering controls
        modules = sorted(stage_data["code_module"].unique())
        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            sel_mod = st.selectbox("Select Course Module:", options=modules)
        with c2:
            presentations = sorted(stage_data[stage_data["code_module"] == sel_mod]["code_presentation"].unique())
            sel_pres = st.selectbox("Select Presentation:", options=presentations)

        mod_students = stage_data[
            (stage_data["code_module"] == sel_mod) & (stage_data["code_presentation"] == sel_pres)
        ]

        with c3:
            student_ids = sorted(mod_students["id_student"].unique())
            sel_id = st.selectbox("Select Student ID:", options=student_ids)

        # Pull student record
        st_row = mod_students[mod_students["id_student"] == sel_id].iloc[0]
        st_df = pd.DataFrame([st_row])

        # Inference
        risk_prob = float(model.predict_proba(st_df)[0, 1])
        actual_outcome = st_row["final_result"]

        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            risk_class = "risk-high" if risk_prob >= 0.65 else ("risk-med" if risk_prob >= 0.40 else "risk-low")
            status_text = "HIGH RISK" if risk_prob >= 0.65 else ("MODERATE RISK" if risk_prob >= 0.40 else "LOW RISK")
            st.markdown(f"### Predicted Risk: <span class='{risk_class}'>{risk_prob:.1%}</span>", unsafe_allow_html=True)
            st.caption(f"Status: **{status_text}**")

        with m2:
            st.metric("Actual Final Result", actual_outcome)
        with m3:
            clicks = st_row.get("vle_total_clicks", 0)
            st.metric("VLE Total Clicks", f"{clicks:,.0f}")
        with m4:
            days_inactive = st_row.get("vle_days_since_last_click", 0)
            st.metric("Days Since Last Click", f"{days_inactive:.0f} days")

        # Diagnostic Details
        col_detail1, col_detail2 = st.columns(2)
        with col_detail1:
            st.markdown("#### 👤 Student Profile & History")
            p_data = {
                "Highest Education": st_row["highest_education"],
                "Socioeconomic IMD Band": st_row["imd_band"],
                "Age Band": st_row["age_band"],
                "Studied Credits": int(st_row["studied_credits"]),
                "Previous Attempts": int(st_row["num_of_prev_attempts"]),
                "Disability Declared": st_row["disability"],
                "Registration Timing": f"{int(st_row['date_registration'])} days before start",
            }
            profile_table = pd.DataFrame(list(p_data.items()), columns=["Attribute", "Value"])
            profile_table["Value"] = profile_table["Value"].astype(str)
            st.table(profile_table)

        with col_detail2:
            st.markdown("#### 📊 Behavioral & Assessment Footprint")
            b_data = {}
            if "vle_active_days" in st_row:
                b_data["Active Days on LMS"] = f"{int(st_row['vle_active_days'])} days"
            if "clicks_forumng" in st_row:
                b_data["Forum Interactions"] = f"{int(st_row['clicks_forumng'])} clicks"
            if "clicks_oucontent" in st_row:
                b_data["Course Material Clicks"] = f"{int(st_row['clicks_oucontent'])} clicks"
            if "asmt_num_submitted" in st_row:
                b_data["Assessments Submitted"] = f"{int(st_row['asmt_num_submitted'])}"
                b_data["Average Assessment Score"] = f"{st_row['asmt_avg_score']:.1f} / 100"
                b_data["Average Delay (Days)"] = f"{st_row['asmt_avg_delay']:.1f} days"

            if b_data:
                st.table(pd.DataFrame(list(b_data.items()), columns=["Metric", "Value"]))
            else:
                st.info("No behavioral data recorded prior to Day 0 (Pre-Course).")

        # Advisor Recommendation Card
        st.markdown("#### 💡 Recommended Advisor Action")
        if risk_prob >= 0.65:
            st.error(
                "🚨 **Priority Intervention Recommended:** Student is showing acute disengagement patterns. "
                "Suggested actions: Schedule a 1-on-1 check-in, review first assignment submission roadblocks, "
                "and connect with peer study groups."
            )
        elif risk_prob >= 0.40:
            st.warning(
                "⚠️ **Monitoring Flag:** Student engagement is below cohort benchmark. "
                "Suggested action: Automated prompt reminding them of upcoming deadlines and available tutoring hours."
            )
        else:
            st.success("✅ **On Track:** Student demonstrates consistent digital engagement and timely submissions.")

# -------------------------------------------------------------
# TAB 3: What-If Advisor Intervention Simulator
# -------------------------------------------------------------
with tab_simulator:
    st.subheader("What-If Intervention Counterfactual Simulator")
    st.markdown(
        """
        Simulate how proactive advisor interventions (e.g. encouraging more LMS engagement or submitting pending assignments)
        directly adjust the student's predicted failure probability in real-time.
        """
    )

    if stage_data.empty or model is None or selected_stage == "T0":
        st.info("What-If simulation is active for behavioral checkpoints (T1, T2, T3).")
    else:
        st.markdown(f"**Target Student:** `id_student: {sel_id}` (Current Probability: **{risk_prob:.1%}**)")

        sim_col1, sim_col2 = st.columns(2)
        with sim_col1:
            st.markdown("##### ⚙️ Adjust Engagement Parameters")
            curr_clicks = int(st_row.get("vle_total_clicks", 50))
            add_clicks = st.slider("Additional Content & Forum Clicks:", 0, 500, 100, step=25)

            curr_recency = int(st_row.get("vle_days_since_last_click", 10))
            # Keep the default inside the slider's 0–30 day range for students
            # whose current inactivity period is longer than 35 days.
            default_recency = min(30, max(0, curr_recency - 5))
            new_recency = st.slider("Target Inactivity Recency (Days):", 0, 30, default_recency)

        with sim_col2:
            st.markdown("##### 📝 Adjust Assessment Marks")
            curr_score = float(st_row.get("asmt_avg_score", 50.0))
            new_score = st.slider("Simulated Average Assessment Score:", 0, 100, int(max(curr_score, 65)), step=5)

            new_submits = st.slider(
                "Number of Submitted Assessments:",
                int(st_row.get("asmt_num_submitted", 0)),
                max(int(st_row.get("asmt_num_submitted", 0)) + 2, 4),
                int(st_row.get("asmt_num_submitted", 0)) + 1,
            )

        # Build simulated student row
        sim_row = st_df.copy()
        sim_row["vle_total_clicks"] = curr_clicks + add_clicks
        sim_row["clicks_oucontent"] = sim_row.get("clicks_oucontent", 0) + (add_clicks * 0.6)
        sim_row["clicks_forumng"] = sim_row.get("clicks_forumng", 0) + (add_clicks * 0.4)
        sim_row["vle_days_since_last_click"] = new_recency
        sim_row["asmt_avg_score"] = new_score
        sim_row["asmt_num_submitted"] = new_submits

        sim_prob = float(model.predict_proba(sim_row)[0, 1])
        delta_risk = sim_prob - risk_prob

        st.markdown("---")
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.metric("Original Risk Probability", f"{risk_prob:.1%}")
        with sc2:
            st.metric("Simulated Risk Probability", f"{sim_prob:.1%}", f"{delta_risk:+.1%}", delta_color="inverse")
        with sc3:
            if delta_risk < -0.10:
                st.success("Substantial reduction in predicted academic risk! Intervention is high-leverage.")
            else:
                st.info("Moderate adjustment. Continued monitoring advised.")

# -------------------------------------------------------------
# TAB 4: Algorithmic Fairness & Societal Impact
# -------------------------------------------------------------
with tab_fairness:
    st.subheader("Algorithmic Fairness, Bias Auditing & Societal Implications")
    st.markdown(
        """
        As highlighted in **AI in Business and Society**, deploying automated early-warning tools in education
        carries risks of systemic bias, stereotyping, and deficit-framing if models disproportionately flag
        marginalized student cohorts.
        """
    )

    _, fairness_df = load_evaluation_tables()
    if fairness_df.empty:
        fairness_df = calculate_fairness_metrics()

    if not fairness_df.empty and {
        "protected_attribute", "subgroup", "sample_size", "actual_at_risk_rate",
        "recall_equal_opportunity", "false_positive_rate", "accuracy",
    }.issubset(fairness_df.columns):
        c_f1, c_f2 = st.columns([1, 1])
        with c_f1:
            st.markdown("#### Fairness Metrics by Subgroup (Stage T2 Holdout)")
            attr_filter = st.selectbox("Protected Demographic Attribute:", ["imd_band", "disability", "gender"])
            sub_fair = fairness_df[fairness_df["protected_attribute"] == attr_filter][
                ["subgroup", "sample_size", "actual_at_risk_rate", "recall_equal_opportunity", "false_positive_rate", "accuracy"]
            ]
            st.dataframe(sub_fair, width="stretch", hide_index=True)

        with c_f2:
            imd_plot = fairness_df[fairness_df["protected_attribute"] == "imd_band"].sort_values("subgroup")
            if not imd_plot.empty:
                st.markdown("#### Recall and False Positive Rate by IMD Band")
                st.bar_chart(
                    imd_plot.set_index("subgroup")[["recall_equal_opportunity", "false_positive_rate"]],
                    y_label="Rate",
                )

        st.markdown("---")
        st.markdown(
            """
            ### 📌 Key Ethical Insights for Educational Institutions
            1. **Disproportionate False Positive Rates on Disadvantaged Cohorts:**
               Students in the lowest socioeconomic band (`0-10%`) experience a False Positive Rate of **26.8%**,
               compared to only **12.0%** for students from the most affluent band (`90-100%`).
            2. **Preserving Equal Opportunity:**
               The model achieves **80.5% recall** on at-risk students in the lowest IMD band, ensuring that struggling
               underprivileged students are not missed by intervention programs.
            3. **Operational Policy Recommendation:**
               Early warning alerts must **never be punitive** or automatically affect grades or financial aid.
               Advisors must use alerts strictly as a supportive prompt to offer academic resources and tutoring.
            """
        )
    else:
        st.info("Fairness audit results are unavailable in this deployment bundle.")

