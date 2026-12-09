"""Analysis page: Preprocessing quality checks, EDA visualizations, and ML training/evaluation."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import FEATURE_COLUMNS, FEATURE_LABELS, MODEL_NAMES, TARGET_COLUMN
from src.database import get_model_runs, log_model_run
from src.ml_engine import train_and_evaluate_models
from src.preprocessing import get_data_quality_report, preprocess_for_eda
from src.reports import dataframe_to_csv_bytes, generate_analysis_report_md
from src.visualizations import (
    plot_actual_vs_predicted,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_feature_vs_target,
    plot_model_comparison,
    plot_residuals,
    plot_risk_breakdown,
    plot_target_distribution,
)


def render_analysis_page(df: pd.DataFrame, model_bundle: dict | None) -> dict | None:
    """Render Data Preprocessing, EDA, and Model Training & Evaluation tabs."""
    st.title("📊 Data Analysis & Model Training")
    st.caption(
        "Inspect data quality & preprocessing, explore correlations, train Random Forest & Linear Regression, "
        "and evaluate performance using MAE, RMSE, and R² Score."
    )

    if df.empty or len(df) < 20:
        st.warning("At least 20 student records are needed for EDA and model training. Load the sample dataset first.")
        return model_bundle

    quality_report = get_data_quality_report(df)
    eda_df = preprocess_for_eda(df)

    tab_prep, tab_eda, tab_train = st.tabs(
        ["🧹 Preprocessing & Quality", "🔍 Exploratory Data Analysis", "🤖 Train & Evaluate Models"]
    )

    with tab_prep:
        _render_preprocessing_tab(df, eda_df, quality_report)

    with tab_eda:
        _render_eda_tab(eda_df, quality_report)

    with tab_train:
        model_bundle = _render_training_tab(df, eda_df, quality_report, model_bundle)

    return model_bundle


def _render_preprocessing_tab(raw_df: pd.DataFrame, eda_df: pd.DataFrame, quality_report: dict) -> None:
    st.subheader("Data Quality Audit")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Rows", quality_report["total_rows"])
    m2.metric("Total Columns", quality_report["total_columns"])
    m3.metric("Missing Cells Detected", quality_report["total_missing"])
    m4.metric("Duplicate Student IDs", quality_report["duplicate_ids"])

    st.write("**Column-Level Schema & Missing Values**")
    st.dataframe(quality_report["missing_by_col"], use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Scikit-learn Preprocessing Pipeline")
    st.info(
        """
        To prevent **data leakage**, preprocessing is encapsulated inside a Scikit-learn `ColumnTransformer`
        fitted exclusively on the training split (`X_train`) and applied to test/prediction inputs:
        - **Numeric Features** (`study_hours`, `attendance_pct`, `previous_marks`, `assignments_pct`, `sleep_hours`):
          `SimpleImputer(strategy="median")` → `StandardScaler()` *(scaling applied for Linear Regression)*
        - **Categorical Features** (`extracurricular`, `internet_access`, `parental_support`):
          `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
        """
    )

    if quality_report["total_missing"] > 0:
        rows_with_na = raw_df[raw_df.isna().any(axis=1)]
        st.write(f"**Sample Rows with Missing Values ({len(rows_with_na)} rows before imputation):**")
        st.dataframe(rows_with_na.head(10), use_container_width=True, hide_index=True)

        st.write("**Same Rows After Median / Mode Imputation (for EDA preview):**")
        st.dataframe(eda_df.loc[rows_with_na.index].head(10), use_container_width=True, hide_index=True)


def _render_eda_tab(eda_df: pd.DataFrame, quality_report: dict) -> None:
    st.subheader("Descriptive Statistics")
    st.dataframe(quality_report["numeric_summary"], use_container_width=True)

    st.markdown("---")
    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        fig_dist = plot_target_distribution(eda_df)
        st.pyplot(fig_dist)
        plt.close(fig_dist)
    with c2:
        fig_risk = plot_risk_breakdown(eda_df)
        st.pyplot(fig_risk)
        plt.close(fig_risk)

    st.markdown("---")
    st.subheader("Feature Correlations & Interactive Relationship Explorer")
    col_corr, col_rel = st.columns([1.05, 1.0])
    with col_corr:
        fig_corr = plot_correlation_heatmap(eda_df)
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    with col_rel:
        selected_feature = st.selectbox(
            "Inspect Feature vs. Final Marks",
            options=FEATURE_COLUMNS,
            format_func=lambda col: FEATURE_LABELS.get(col, col),
        )
        fig_rel = plot_feature_vs_target(eda_df, selected_feature)
        st.pyplot(fig_rel)
        plt.close(fig_rel)


def _render_training_tab(
    raw_df: pd.DataFrame,
    eda_df: pd.DataFrame,
    quality_report: dict,
    model_bundle: dict | None,
) -> dict | None:
    st.subheader("Train-Test Split & Model Configuration")

    c1, c2, c3, c4 = st.columns(4)
    test_pct = c1.slider("Test Split (%)", min_value=10, max_value=40, value=20, step=5)
    random_state = c2.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1)
    rf_trees = c3.slider("RF Trees (n_estimators)", min_value=50, max_value=400, value=150, step=25)
    rf_depth = c4.slider("RF Max Depth (0 = Unlimited)", min_value=0, max_value=25, value=10, step=1)

    if st.button("🚀 Train & Evaluate Random Forest and Linear Regression", type="primary"):
        with st.spinner("Splitting dataset, fitting Scikit-learn pipelines, and evaluating on test set..."):
            bundle = train_and_evaluate_models(
                raw_df,
                test_size=test_pct / 100.0,
                random_state=int(random_state),
                rf_n_estimators=int(rf_trees),
                rf_max_depth=int(rf_depth) if rf_depth > 0 else None,
            )
            for _, row in bundle["metrics_df"].iterrows():
                log_model_run(
                    model_name=str(row["Model"]),
                    mae=float(row["MAE"]),
                    rmse=float(row["RMSE"]),
                    r2=float(row["R2 Score"]),
                    train_size=int(row["Train Rows"]),
                    test_size=int(row["Test Rows"]),
                )
            st.session_state["model_bundle"] = bundle
            model_bundle = bundle
            st.success(
                f"Training complete! Best model on test split: **{bundle['best_model_name']}** "
                f"({bundle['train_size']} train rows / {bundle['test_size']} test rows)."
            )

    if model_bundle is None:
        st.info("Click **Train & Evaluate** above to fit both Scikit-learn models and inspect MAE, RMSE, and R².")
        return None

    metrics_df: pd.DataFrame = model_bundle["metrics_df"]
    st.markdown("---")
    st.subheader("Model Evaluation Comparison (Held-Out Test Set)")
    st.caption(
        f"Last trained: `{model_bundle['trained_at']}` | "
        f"Train rows: **{model_bundle['train_size']}** | Test rows: **{model_bundle['test_size']}** | "
        f"Recommended Best Model: **{model_bundle['best_model_name']}**"
    )

    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    fig_cmp = plot_model_comparison(metrics_df)
    st.pyplot(fig_cmp)
    plt.close(fig_cmp)

    st.markdown("---")
    st.subheader("Diagnostic Plots & Feature Importance")
    inspect_model = st.radio(
        "Select Model to Inspect",
        options=MODEL_NAMES,
        index=MODEL_NAMES.index(model_bundle["best_model_name"]),
        horizontal=True,
    )

    d1, d2 = st.columns(2)
    with d1:
        fig_avp = plot_actual_vs_predicted(model_bundle["test_predictions_df"], inspect_model)
        st.pyplot(fig_avp)
        plt.close(fig_avp)
    with d2:
        fig_res = plot_residuals(model_bundle["test_predictions_df"], inspect_model)
        st.pyplot(fig_res)
        plt.close(fig_res)

    fig_imp = plot_feature_importance(model_bundle["feature_importances"][inspect_model], inspect_model)
    st.pyplot(fig_imp)
    plt.close(fig_imp)

    st.markdown("---")
    st.subheader("Downloadable Reports")
    report_md = generate_analysis_report_md(eda_df, quality_report, model_bundle)
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label="📄 Download Full Analysis Report (.md)",
            data=report_md.encode("utf-8"),
            file_name="student_performance_analysis_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="📊 Download Model Metrics (.csv)",
            data=dataframe_to_csv_bytes(metrics_df),
            file_name="model_evaluation_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            label="🎯 Download Test Predictions (.csv)",
            data=dataframe_to_csv_bytes(model_bundle["test_predictions_df"]),
            file_name="test_set_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )

    runs_df = get_model_runs(limit=20)
    if not runs_df.empty:
        with st.expander("🕒 Historical Model Training Runs (SQLite Log)"):
            st.dataframe(runs_df, use_container_width=True, hide_index=True)

    return model_bundle
