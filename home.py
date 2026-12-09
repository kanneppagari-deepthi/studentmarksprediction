"""Home page for the Student Performance Prediction System."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import TARGET_COLUMN
from src.database import get_predictions_history
from src.ml_engine import classify_academic_risk
from src.visualizations import plot_risk_breakdown, plot_target_distribution


def render_home(df: pd.DataFrame, model_bundle: dict | None) -> None:
    """Render the executive overview dashboard."""
    st.markdown(
        """
        <div class="hero-banner">
            <h2>🎓 Student Performance Prediction & Academic Risk Dashboard</h2>
            <p>
                End-to-end machine learning analytics platform powered by <strong>Pandas</strong>,
                <strong>Scikit-learn</strong>, <strong>SQLite</strong>, and <strong>Streamlit</strong>.
                Monitor student cohorts, evaluate Random Forest & Linear Regression models, and identify at-risk learners early.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_students = len(df)
    avg_marks = float(df[TARGET_COLUMN].mean()) if not df.empty else 0.0
    high_risk_count = (
        int((df[TARGET_COLUMN] < 50.0).sum()) if not df.empty and TARGET_COLUMN in df.columns else 0
    )
    high_risk_pct = (high_risk_count / total_students * 100) if total_students else 0.0

    if model_bundle is not None:
        best_name = model_bundle["best_model_name"]
        best_row = model_bundle["metrics_df"].iloc[0]
        model_kpi_val = f"{best_row['R2 Score']:.3f}"
        model_kpi_sub = f"{best_name} (MAE {best_row['MAE']:.2f})"
    else:
        model_kpi_val = "Not Trained"
        model_kpi_sub = "Train in Analysis tab"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Students (SQLite)", f"{total_students:,}")
    c2.metric("Average Final Marks", f"{avg_marks:.1f}%")
    c3.metric("High-Risk Students (<50%)", f"{high_risk_count}", f"{high_risk_pct:.1f}% of cohort", delta_color="inverse")
    c4.metric("Best Model R² Score", model_kpi_val, model_kpi_sub)

    st.markdown("---")
    st.subheader("Workflow Overview")
    w1, w2, w3, w4 = st.columns(4)
    with w1:
        st.info("**1. Dataset**\n\nManage SQLite records, enter students manually, or upload custom CSV datasets.")
    with w2:
        st.info("**2. Analysis & EDA**\n\nInspect missing values, correlations, and train Random Forest & Linear Regression.")
    with w3:
        st.info("**3. Evaluation**\n\nCompare MAE, RMSE, and R² scores, view residual plots, and export Markdown reports.")
    with w4:
        st.info("**4. Prediction**\n\nPredict marks & academic risk for individual students or batch CSV cohorts.")

    if not df.empty:
        st.markdown("---")
        col_left, col_right = st.columns([1.2, 1.0])
        with col_left:
            fig1 = plot_target_distribution(df)
            st.pyplot(fig1)
            plt.close(fig1)
        with col_right:
            fig2 = plot_risk_breakdown(df)
            st.pyplot(fig2)
            plt.close(fig2)

        st.subheader("Cohort Snapshot (Latest 10 Records)")
        preview = df.tail(10).copy()
        preview["Academic Risk"] = preview[TARGET_COLUMN].apply(lambda m: classify_academic_risk(m)["badge"])
        st.dataframe(preview, use_container_width=True, hide_index=True)

    history_df = get_predictions_history(limit=10)
    if not history_df.empty:
        st.markdown("---")
        st.subheader("Recent Predictions Logged in SQLite")
        st.dataframe(history_df, use_container_width=True, hide_index=True)
