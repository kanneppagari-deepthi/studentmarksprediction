"""Main Streamlit entrypoint for the Student Performance Prediction System."""

from __future__ import annotations

import streamlit as st

from src.database import get_all_students, seed_sample_data_if_empty
from src.ml_engine import load_saved_models
from src.ui.about_page import render_about_page
from src.ui.analysis_page import render_analysis_page
from src.ui.dataset_page import render_dataset_page
from src.ui.home import render_home
from src.ui.prediction_page import render_prediction_page

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .hero-banner {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 60%, #0EA5E9 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.8rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.22);
        }
        .hero-banner h2 {
            margin: 0 0 0.45rem 0;
            color: #FFFFFF;
            font-size: 1.6rem;
        }
        .hero-banner p {
            margin: 0;
            color: #E0F2FE;
            font-size: 0.98rem;
            line-height: 1.5;
        }
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            padding: 0.85rem 1rem;
            border-radius: 10px;
        }
        div[data-testid="stMetric"] label {
            color: #475569;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def main() -> None:
    seed_sample_data_if_empty()
    df = get_all_students()

    if "model_bundle" not in st.session_state:
        st.session_state["model_bundle"] = load_saved_models()

    model_bundle = st.session_state.get("model_bundle")

    with st.sidebar:
        st.markdown("## 🎓 EduPredict AI")
        st.caption("Student Performance & Risk Analytics")
        page = st.radio(
            "Navigation",
            options=["Home", "Dataset", "Analysis", "Prediction", "About"],
            format_func=lambda p: {
                "Home": "🏠 Home",
                "Dataset": "📂 Dataset",
                "Analysis": "📊 Analysis",
                "Prediction": "🎯 Prediction",
                "About": "ℹ️ About",
            }[p],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("**System Status**")
        st.write(f"Records in SQLite: **{len(df)}**")
        if model_bundle is not None:
            best = model_bundle["best_model_name"]
            best_r2 = model_bundle["metrics_df"].iloc[0]["R2 Score"]
            st.success(f"Models Ready\n\nBest: **{best}** (R² {best_r2:.3f})")
        else:
            st.info("Models not trained yet.\nGo to **Analysis** or **Prediction**.")

    if page == "Home":
        render_home(df, model_bundle)
    elif page == "Dataset":
        render_dataset_page(df)
    elif page == "Analysis":
        updated = render_analysis_page(df, model_bundle)
        if updated is not None:
            st.session_state["model_bundle"] = updated
    elif page == "Prediction":
        updated = render_prediction_page(df, model_bundle)
        if updated is not None:
            st.session_state["model_bundle"] = updated
    elif page == "About":
        render_about_page()


if __name__ == "__main__":
    main()
