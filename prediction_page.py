"""Prediction page: individual student marks & risk prediction, batch CSV scoring, and SQLite history."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import (
    CATEGORICAL_OPTIONS,
    FEATURE_BOUNDS,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    MODEL_NAMES,
)
from src.database import get_predictions_history, log_model_run, log_prediction
from src.ml_engine import (
    predict_batch,
    predict_single_student,
    train_and_evaluate_models,
)
from src.preprocessing import validate_and_clean_dataframe
from src.reports import dataframe_to_csv_bytes, generate_student_report_txt
from src.visualizations import plot_risk_breakdown


def render_prediction_page(df: pd.DataFrame, model_bundle: dict | None) -> dict | None:
    """Render Individual Prediction, Batch CSV Prediction, and Prediction History tabs."""
    st.title("🎯 Student Marks & Academic Risk Prediction")
    st.caption(
        "Predict final exam marks and classify academic risk (High / Medium / Low) using trained "
        "Random Forest and Linear Regression models."
    )

    if model_bundle is None:
        if df.empty or len(df) < 20:
            st.warning("At least 20 training records are required. Please populate the Dataset page first.")
            return None
        with st.spinner("No trained model loaded yet — training Random Forest & Linear Regression automatically..."):
            model_bundle = train_and_evaluate_models(df)
            for _, row in model_bundle["metrics_df"].iterrows():
                log_model_run(
                    model_name=str(row["Model"]),
                    mae=float(row["MAE"]),
                    rmse=float(row["RMSE"]),
                    r2=float(row["R2 Score"]),
                    train_size=int(row["Train Rows"]),
                    test_size=int(row["Test Rows"]),
                )
            st.session_state["model_bundle"] = model_bundle
            st.success(f"Models trained automatically! Active best model: **{model_bundle['best_model_name']}**.")

    tab_single, tab_batch, tab_history = st.tabs(
        ["🧑‍🎓 Single Student Prediction", "📦 Batch CSV Prediction", "🕒 Prediction History"]
    )

    with tab_single:
        _render_single_prediction(model_bundle)

    with tab_batch:
        _render_batch_prediction(model_bundle)

    with tab_history:
        _render_prediction_history()

    return model_bundle


def _render_single_prediction(model_bundle: dict) -> None:
    st.subheader("Enter Student Profile")

    best_idx = MODEL_NAMES.index(model_bundle["best_model_name"])
    selected_model = st.selectbox(
        "Select Prediction Model",
        options=MODEL_NAMES,
        index=best_idx,
        help="Defaults to the model with the highest test R² score.",
    )

    with st.form("single_prediction_form"):
        c1, c2 = st.columns(2)
        student_id = c1.text_input("Student ID", value="STU9001")
        student_name = c2.text_input("Student Name", value="Alex Rivera")

        c3, c4, c5 = st.columns(3)
        study_hours = c3.slider(
            FEATURE_LABELS["study_hours"],
            min_value=float(FEATURE_BOUNDS["study_hours"][0]),
            max_value=float(FEATURE_BOUNDS["study_hours"][1]),
            value=float(FEATURE_BOUNDS["study_hours"][2]),
            step=float(FEATURE_BOUNDS["study_hours"][3]),
        )
        attendance_pct = c4.slider(
            FEATURE_LABELS["attendance_pct"],
            min_value=float(FEATURE_BOUNDS["attendance_pct"][0]),
            max_value=float(FEATURE_BOUNDS["attendance_pct"][1]),
            value=float(FEATURE_BOUNDS["attendance_pct"][2]),
            step=float(FEATURE_BOUNDS["attendance_pct"][3]),
        )
        previous_marks = c5.slider(
            FEATURE_LABELS["previous_marks"],
            min_value=float(FEATURE_BOUNDS["previous_marks"][0]),
            max_value=float(FEATURE_BOUNDS["previous_marks"][1]),
            value=float(FEATURE_BOUNDS["previous_marks"][2]),
            step=float(FEATURE_BOUNDS["previous_marks"][3]),
        )

        c6, c7, c8 = st.columns(3)
        assignments_pct = c6.slider(
            FEATURE_LABELS["assignments_pct"],
            min_value=float(FEATURE_BOUNDS["assignments_pct"][0]),
            max_value=float(FEATURE_BOUNDS["assignments_pct"][1]),
            value=float(FEATURE_BOUNDS["assignments_pct"][2]),
            step=float(FEATURE_BOUNDS["assignments_pct"][3]),
        )
        sleep_hours = c7.slider(
            FEATURE_LABELS["sleep_hours"],
            min_value=float(FEATURE_BOUNDS["sleep_hours"][0]),
            max_value=float(FEATURE_BOUNDS["sleep_hours"][1]),
            value=float(FEATURE_BOUNDS["sleep_hours"][2]),
            step=float(FEATURE_BOUNDS["sleep_hours"][3]),
        )
        extracurricular = c8.selectbox(
            FEATURE_LABELS["extracurricular"], options=CATEGORICAL_OPTIONS["extracurricular"]
        )

        c9, c10 = st.columns(2)
        internet_access = c9.selectbox(
            FEATURE_LABELS["internet_access"], options=CATEGORICAL_OPTIONS["internet_access"]
        )
        parental_support = c10.selectbox(
            FEATURE_LABELS["parental_support"], options=CATEGORICAL_OPTIONS["parental_support"], index=1
        )

        submitted = st.form_submit_button("🔮 Predict Marks & Academic Risk", type="primary")

    if submitted:
        features = {
            "study_hours": study_hours,
            "attendance_pct": attendance_pct,
            "previous_marks": previous_marks,
            "assignments_pct": assignments_pct,
            "sleep_hours": sleep_hours,
            "extracurricular": extracurricular,
            "internet_access": internet_access,
            "parental_support": parental_support,
        }

        primary_pipeline = model_bundle["pipelines"][selected_model]
        primary_result = predict_single_student(primary_pipeline, features)

        other_model = [m for m in MODEL_NAMES if m != selected_model][0]
        other_result = predict_single_student(model_bundle["pipelines"][other_model], features)

        log_prediction(
            student_id=student_id.strip() or "N/A",
            student_name=student_name.strip() or "Unnamed Student",
            model_used=selected_model,
            predicted_marks=primary_result["predicted_marks"],
            risk_level=primary_result["risk_level"],
            input_features=features,
        )

        st.session_state["last_prediction"] = {
            "student_id": student_id.strip() or "N/A",
            "student_name": student_name.strip() or "Unnamed Student",
            "selected_model": selected_model,
            "other_model": other_model,
            "features": features,
            "primary_result": primary_result,
            "other_result": other_result,
        }

    last = st.session_state.get("last_prediction")
    if last:
        res = last["primary_result"]
        other_res = last["other_result"]
        st.markdown("---")
        st.subheader(f"Prediction Result for {last['student_name']} (`{last['student_id']}`)")

        r1, r2, r3 = st.columns(3)
        r1.metric(
            f"Predicted Final Marks ({last['selected_model']})",
            f"{res['predicted_marks']:.1f} / 100",
        )
        r2.metric(
            f"{last['other_model']} Comparison",
            f"{other_res['predicted_marks']:.1f} / 100",
            f"{res['predicted_marks'] - other_res['predicted_marks']:+.1f} diff",
        )
        r3.markdown(
            f"""
            <div style="background-color:{res['bg_color']}; border-left: 5px solid {res['color']};
                        padding: 12px 16px; border-radius: 8px;">
                <div style="font-size: 0.85rem; color: #374151; font-weight: 600;">Academic Risk Tier</div>
                <div style="font-size: 1.35rem; color: {res['color']}; font-weight: 700;">{res['badge']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(min(max(int(round(res["predicted_marks"])), 0), 100))
        st.write(f"**Assessment:** {res['summary']}")

        st.write("**Actionable Recommendations:**")
        for rec in res["recommendations"]:
            st.markdown(f"- {rec}")

        report_txt = generate_student_report_txt(
            student_id=last["student_id"],
            student_name=last["student_name"],
            features=last["features"],
            prediction_result=res,
            model_used=last["selected_model"],
        )
        st.download_button(
            label="⬇️ Download Individual Student Report (.txt)",
            data=report_txt.encode("utf-8"),
            file_name=f"student_report_{last['student_id']}.txt",
            mime="text/plain",
        )


def _render_batch_prediction(model_bundle: dict) -> None:
    st.subheader("Batch Predict Student Cohort from CSV")
    st.write(
        "Upload a CSV containing student feature columns (`"
        + "`, `".join(FEATURE_COLUMNS)
        + "`). `student_id` and `student_name` are optional."
    )

    sample_batch = pd.DataFrame(
        [
            {
                "student_id": "NEW001",
                "student_name": "Riya Verma",
                "study_hours": 6.0,
                "attendance_pct": 92.0,
                "previous_marks": 80.0,
                "assignments_pct": 88.0,
                "sleep_hours": 7.5,
                "extracurricular": "Yes",
                "internet_access": "Yes",
                "parental_support": "High",
            },
            {
                "student_id": "NEW002",
                "student_name": "Ethan Brooks",
                "study_hours": 1.5,
                "attendance_pct": 54.0,
                "previous_marks": 41.0,
                "assignments_pct": 48.0,
                "sleep_hours": 5.0,
                "extracurricular": "No",
                "internet_access": "No",
                "parental_support": "Low",
            },
        ]
    )
    st.download_button(
        label="📄 Download Batch Prediction Template (.csv)",
        data=dataframe_to_csv_bytes(sample_batch),
        file_name="batch_prediction_template.csv",
        mime="text/csv",
    )

    batch_model = st.selectbox(
        "Model for Batch Scoring",
        options=MODEL_NAMES,
        index=MODEL_NAMES.index(model_bundle["best_model_name"]),
        key="batch_model_select",
    )
    uploaded = st.file_uploader("Upload Cohort CSV for Prediction", type=["csv"], key="batch_csv_uploader")
    if uploaded is None:
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    cleaned_df, warnings, errors = validate_and_clean_dataframe(raw_df, require_target=False)
    for err in errors:
        st.error(err)
    for warn in warnings:
        st.warning(warn)

    if errors or cleaned_df.empty:
        return

    scored_df = predict_batch(model_bundle["pipelines"][batch_model], cleaned_df)
    st.success(f"Generated predictions for **{len(scored_df)}** students using **{batch_model}**.")

    b1, b2, b3 = st.columns(3)
    b1.metric("Cohort Predicted Avg", f"{scored_df['predicted_marks'].mean():.1f}%")
    b2.metric("High Risk Count (<50%)", int((scored_df["risk_level"] == "High Risk").sum()))
    b3.metric("Low Risk Count (>=70%)", int((scored_df["risk_level"] == "Low Risk").sum()))

    fig_batch = plot_risk_breakdown(scored_df, score_col="predicted_marks")
    st.pyplot(fig_batch)
    plt.close(fig_batch)

    st.dataframe(scored_df, use_container_width=True, hide_index=True)

    st.download_button(
        label="⬇️ Download Batch Predictions Report (.csv)",
        data=dataframe_to_csv_bytes(scored_df),
        file_name="batch_student_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def _render_prediction_history() -> None:
    st.subheader("Logged Predictions (SQLite)")
    history_df = get_predictions_history(limit=200)
    if history_df.empty:
        st.info("No predictions logged yet. Run a prediction in the Single Student tab to populate history.")
        return

    st.dataframe(history_df, use_container_width=True, hide_index=True)
    st.download_button(
        label="⬇️ Download Prediction History (.csv)",
        data=dataframe_to_csv_bytes(history_df),
        file_name="prediction_history.csv",
        mime="text/csv",
    )
