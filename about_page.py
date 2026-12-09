"""About page: Architecture, ML methodology, risk thresholds, and tech stack."""

from __future__ import annotations

import streamlit as st

from src.config import RISK_HIGH_MAX, RISK_MEDIUM_MAX


def render_about_page() -> None:
    """Render system documentation and technical overview."""
    st.title("ℹ️ About the Student Performance Prediction System")
    st.caption("Local, transparent, Scikit-learn powered academic analytics with zero paid APIs.")

    st.subheader("System Architecture")
    st.markdown(
        """
        This application implements a complete end-to-end machine learning workflow:
        1. **Storage Layer (`SQLite`)**: Persists student profiles, model training runs, and individual predictions in
           `data/student_performance.db`, seeded automatically from `data/sample_student_data.csv` (300 records).
        2. **Validation & Preprocessing (`Pandas` + `Scikit-learn`)**: Validates uploaded CSVs, handles duplicates and
           type coercion, and builds leakage-free `ColumnTransformer` pipelines (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`).
        3. **Exploratory Data Analysis (`Matplotlib` + `Seaborn`)**: Visualizes mark distributions, risk breakdowns,
           correlation matrices, and feature-vs-target trends.
        4. **Machine Learning (`Scikit-learn`)**: Performs configurable `train_test_split`, trains both
           **Random Forest Regressor** and **Linear Regression**, and evaluates on held-out test data using
           **MAE**, **RMSE**, and **R² Score**.
        5. **Risk Classification & Reporting**: Converts predicted marks into actionable academic risk tiers and
           exports CSV, Markdown, and text reports.
        """
    )

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Academic Risk Thresholds")
        st.markdown(
            f"""
            | Risk Tier | Predicted Final Marks | Recommended Action |
            | :--- | :--- | :--- |
            | 🔴 **High Risk** | `< {RISK_HIGH_MAX:.0f}%` | Immediate advisor intervention & tutoring |
            | 🟡 **Medium Risk** | `{RISK_HIGH_MAX:.0f}% – {RISK_MEDIUM_MAX - 0.1:.1f}%` | Bi-weekly mentoring & study plan |
            | 🟢 **Low Risk** | `>= {RISK_MEDIUM_MAX:.0f}%` | On track; maintain consistent habits |
            """
        )

    with c2:
        st.subheader("Evaluation Metrics")
        st.markdown(
            """
            - **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual marks (lower is better).
            - **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors more heavily than MAE (lower is better).
            - **R² Score (Coefficient of Determination):** Proportion of variance in final marks explained by the model
              (closer to `1.0` is better).
            """
        )

    st.markdown("---")
    st.subheader("Technology Stack")
    st.markdown(
        """
        - **Frontend & Dashboard:** Streamlit
        - **Data Manipulation:** Pandas, NumPy
        - **Machine Learning:** Scikit-learn (`RandomForestRegressor`, `LinearRegression`, `ColumnTransformer`, `Pipeline`)
        - **Visualization:** Matplotlib, Seaborn
        - **Database:** Python built-in `sqlite3`
        - **Model Persistence:** Joblib
        """
    )
