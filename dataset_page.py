"""Dataset management page: SQLite viewer, manual student entry, and CSV upload."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import (
    CATEGORICAL_OPTIONS,
    FEATURE_BOUNDS,
    FEATURE_LABELS,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)
from src.database import (
    bulk_insert_students,
    delete_student,
    insert_student,
    reset_to_sample_data,
)
from src.ml_engine import classify_academic_risk
from src.preprocessing import validate_and_clean_dataframe
from src.reports import dataframe_to_csv_bytes


def render_dataset_page(df: pd.DataFrame) -> None:
    """Render the Dataset management tabs."""
    st.title("📂 Dataset & SQLite Student Registry")
    st.caption("View, filter, manually enter, or bulk upload student records stored locally in SQLite.")

    tab_view, tab_manual, tab_upload = st.tabs(
        ["📋 Database Explorer", "✍️ Manual Student Entry", "📤 CSV Upload"]
    )

    with tab_view:
        _render_database_explorer(df)

    with tab_manual:
        _render_manual_entry_form(df)

    with tab_upload:
        _render_csv_upload()


def _render_database_explorer(df: pd.DataFrame) -> None:
    if df.empty:
        st.warning("No student records found in the database. Reset to sample data or upload a CSV.")
        if st.button("Load Sample Dataset (300 Students)", type="primary"):
            count = reset_to_sample_data()
            st.success(f"Loaded {count} sample student records into SQLite.")
            st.rerun()
        return

    working_df = df.copy()
    working_df["risk_tier"] = working_df[TARGET_COLUMN].apply(
        lambda m: classify_academic_risk(m)["risk_level"]
    )

    f1, f2, f3 = st.columns([2, 1.2, 1])
    search_query = f1.text_input("Search by Student ID or Name", placeholder="e.g. STU1001 or Aarav")
    risk_filter = f2.multiselect(
        "Filter by Academic Risk",
        options=["High Risk", "Medium Risk", "Low Risk"],
        default=["High Risk", "Medium Risk", "Low Risk"],
    )
    support_filter = f3.multiselect(
        "Parental Support",
        options=CATEGORICAL_OPTIONS["parental_support"],
        default=CATEGORICAL_OPTIONS["parental_support"],
    )

    filtered = working_df[working_df["risk_tier"].isin(risk_filter)]
    if support_filter:
        filtered = filtered[
            filtered["parental_support"].isin(support_filter) | filtered["parental_support"].isna()
        ]
    if search_query.strip():
        q = search_query.strip().lower()
        filtered = filtered[
            filtered["student_id"].str.lower().str.contains(q, na=False)
            | filtered["student_name"].str.lower().str.contains(q, na=False)
        ]

    st.write(f"Showing **{len(filtered)}** of **{len(working_df)}** records.")
    st.dataframe(filtered, use_container_width=True, hide_index=True, height=400)

    col_dl, col_del, col_reset = st.columns([1.2, 1.5, 1.3])
    with col_dl:
        st.download_button(
            label="⬇️ Download Dataset (CSV)",
            data=dataframe_to_csv_bytes(df),
            file_name="student_dataset_export.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_del:
        del_id = st.selectbox(
            "Delete record by Student ID",
            options=[""] + df["student_id"].tolist(),
            label_visibility="collapsed",
        )
        if st.button("🗑️ Delete Selected Student", use_container_width=True, disabled=(del_id == "")):
            if delete_student(del_id):
                st.success(f"Deleted student `{del_id}` from SQLite.")
                st.rerun()

    with col_reset:
        if st.button("🔄 Reset to Sample Dataset", use_container_width=True):
            count = reset_to_sample_data()
            st.session_state.pop("model_bundle", None)
            st.success(f"Database reset to {count} sample student records.")
            st.rerun()


def _render_manual_entry_form(df: pd.DataFrame) -> None:
    st.subheader("Add or Update a Student Record")
    st.write("Enter a student's academic metrics below. Existing `student_id` values will be updated.")

    next_num = len(df) + 1001 if not df.empty else 1001
    default_id = f"STU{next_num}"

    with st.form("manual_student_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        student_id = c1.text_input("Student ID *", value=default_id)
        student_name = c2.text_input("Student Name *", placeholder="e.g. Priya Sharma")

        c3, c4, c5 = st.columns(3)
        study_hours = c3.number_input(
            FEATURE_LABELS["study_hours"],
            min_value=FEATURE_BOUNDS["study_hours"][0],
            max_value=FEATURE_BOUNDS["study_hours"][1],
            value=FEATURE_BOUNDS["study_hours"][2],
            step=FEATURE_BOUNDS["study_hours"][3],
        )
        attendance_pct = c4.number_input(
            FEATURE_LABELS["attendance_pct"],
            min_value=FEATURE_BOUNDS["attendance_pct"][0],
            max_value=FEATURE_BOUNDS["attendance_pct"][1],
            value=FEATURE_BOUNDS["attendance_pct"][2],
            step=FEATURE_BOUNDS["attendance_pct"][3],
        )
        previous_marks = c5.number_input(
            FEATURE_LABELS["previous_marks"],
            min_value=FEATURE_BOUNDS["previous_marks"][0],
            max_value=FEATURE_BOUNDS["previous_marks"][1],
            value=FEATURE_BOUNDS["previous_marks"][2],
            step=FEATURE_BOUNDS["previous_marks"][3],
        )

        c6, c7, c8 = st.columns(3)
        assignments_pct = c6.number_input(
            FEATURE_LABELS["assignments_pct"],
            min_value=FEATURE_BOUNDS["assignments_pct"][0],
            max_value=FEATURE_BOUNDS["assignments_pct"][1],
            value=FEATURE_BOUNDS["assignments_pct"][2],
            step=FEATURE_BOUNDS["assignments_pct"][3],
        )
        sleep_hours = c7.number_input(
            FEATURE_LABELS["sleep_hours"],
            min_value=FEATURE_BOUNDS["sleep_hours"][0],
            max_value=FEATURE_BOUNDS["sleep_hours"][1],
            value=FEATURE_BOUNDS["sleep_hours"][2],
            step=FEATURE_BOUNDS["sleep_hours"][3],
        )
        final_marks = c8.number_input(
            "Observed Final Marks (%) *",
            min_value=0.0,
            max_value=100.0,
            value=75.0,
            step=0.5,
        )

        c9, c10, c11 = st.columns(3)
        extracurricular = c9.selectbox(
            FEATURE_LABELS["extracurricular"], options=CATEGORICAL_OPTIONS["extracurricular"]
        )
        internet_access = c10.selectbox(
            FEATURE_LABELS["internet_access"], options=CATEGORICAL_OPTIONS["internet_access"]
        )
        parental_support = c11.selectbox(
            FEATURE_LABELS["parental_support"], options=CATEGORICAL_OPTIONS["parental_support"], index=1
        )

        submitted = st.form_submit_button("💾 Save Student to SQLite", type="primary")
        if submitted:
            if not student_id.strip() or not student_name.strip():
                st.error("Both Student ID and Student Name are required.")
            else:
                insert_student(
                    {
                        "student_id": student_id.strip(),
                        "student_name": student_name.strip(),
                        "study_hours": study_hours,
                        "attendance_pct": attendance_pct,
                        "previous_marks": previous_marks,
                        "assignments_pct": assignments_pct,
                        "sleep_hours": sleep_hours,
                        "extracurricular": extracurricular,
                        "internet_access": internet_access,
                        "parental_support": parental_support,
                        "final_marks": final_marks,
                    }
                )
                st.success(f"Saved **{student_name.strip()}** (`{student_id.strip()}`) to SQLite.")
                st.rerun()


def _render_csv_upload() -> None:
    st.subheader("Upload Student Dataset (CSV)")
    st.write(
        "Required columns: `" + "`, `".join(REQUIRED_COLUMNS) + "`"
    )

    template_df = pd.DataFrame(
        [
            {
                "student_id": "STU5001",
                "student_name": "Sample Student",
                "study_hours": 5.5,
                "attendance_pct": 88.0,
                "previous_marks": 76.0,
                "assignments_pct": 85.0,
                "sleep_hours": 7.5,
                "extracurricular": "Yes",
                "internet_access": "Yes",
                "parental_support": "High",
                "final_marks": 81.5,
            }
        ]
    )
    st.download_button(
        label="📄 Download CSV Template",
        data=dataframe_to_csv_bytes(template_df),
        file_name="student_upload_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="dataset_csv_uploader")
    if uploaded is None:
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    cleaned_df, warnings, errors = validate_and_clean_dataframe(raw_df, require_target=True)
    for err in errors:
        st.error(err)
    for warn in warnings:
        st.warning(warn)

    if errors or cleaned_df.empty:
        return

    st.success(f"Validated **{len(cleaned_df)}** student records ready to import.")
    st.dataframe(cleaned_df.head(15), use_container_width=True, hide_index=True)

    mode = st.radio(
        "Import Mode",
        options=["Append / Update Existing Records", "Replace Entire Database"],
        horizontal=True,
    )
    if st.button("📥 Import Validated Records into SQLite", type="primary"):
        replace = mode == "Replace Entire Database"
        count = bulk_insert_students(cleaned_df, replace_existing=replace)
        st.session_state.pop("model_bundle", None)
        st.success(f"Successfully imported **{count}** student records into SQLite!")
        st.rerun()
