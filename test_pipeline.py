"""Automated tests for data generation, SQLite DB, preprocessing, ML models, reports, and charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import REQUIRED_COLUMNS
from src.data_generator import generate_sample_dataset
from src.database import (
    delete_student,
    get_all_students,
    get_model_runs,
    get_predictions_history,
    init_db,
    insert_student,
    log_model_run,
    log_prediction,
    seed_sample_data_if_empty,
)
from src.ml_engine import (
    classify_academic_risk,
    predict_batch,
    predict_single_student,
    train_and_evaluate_models,
)
from src.preprocessing import (
    get_data_quality_report,
    preprocess_for_eda,
    validate_and_clean_dataframe,
)
from src.reports import generate_analysis_report_md, generate_student_report_txt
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


def test_sample_dataset_generation(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    df = generate_sample_dataset(n_students=120, seed=42, save_path=csv_path)
    assert csv_path.exists()
    assert len(df) == 120
    assert list(df.columns) == REQUIRED_COLUMNS
    assert df["final_marks"].between(0, 100).all()


def test_sqlite_crud_and_logging(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    csv_path = tmp_path / "sample.csv"
    generate_sample_dataset(n_students=50, seed=7, save_path=csv_path)

    init_db(db_path)
    seeded = seed_sample_data_if_empty(db_path=db_path, sample_csv=csv_path)
    assert seeded == 50

    df = get_all_students(db_path=db_path)
    assert len(df) == 50

    insert_student(
        {
            "student_id": "STU9999",
            "student_name": "Test Learner",
            "study_hours": 6.0,
            "attendance_pct": 90.0,
            "previous_marks": 82.0,
            "assignments_pct": 85.0,
            "sleep_hours": 7.5,
            "extracurricular": "Yes",
            "internet_access": "Yes",
            "parental_support": "High",
            "final_marks": 84.0,
        },
        db_path=db_path,
    )
    df_after = get_all_students(db_path=db_path)
    assert len(df_after) == 51
    assert "STU9999" in df_after["student_id"].values

    assert delete_student("STU9999", db_path=db_path) is True
    assert len(get_all_students(db_path=db_path)) == 50

    log_prediction(
        student_id="STU1001",
        student_name="Aarav",
        model_used="Random Forest",
        predicted_marks=77.5,
        risk_level="Low Risk",
        input_features={"study_hours": 5.0},
        db_path=db_path,
    )
    preds = get_predictions_history(db_path=db_path)
    assert len(preds) == 1
    assert preds.iloc[0]["risk_level"] == "Low Risk"

    log_model_run("Random Forest", 3.1, 4.0, 0.89, 40, 10, db_path=db_path)
    runs = get_model_runs(db_path=db_path)
    assert len(runs) == 1


def test_validation_and_preprocessing() -> None:
    raw = pd.DataFrame(
        [
            {
                "student_id": "S1",
                "student_name": "Alice",
                "study_hours": "5.0",
                "attendance_pct": 90,
                "previous_marks": 80,
                "assignments_pct": 85,
                "sleep_hours": 7.5,
                "extracurricular": "yes",
                "internet_access": "YES",
                "parental_support": "high",
                "final_marks": 82,
            },
            {
                "student_id": "S1",
                "student_name": "Alice Updated",
                "study_hours": "5.5",
                "attendance_pct": 92,
                "previous_marks": 80,
                "assignments_pct": 85,
                "sleep_hours": 7.5,
                "extracurricular": "Yes",
                "internet_access": "Yes",
                "parental_support": "High",
                "final_marks": 84,
            },
        ]
    )
    cleaned, warnings, errors = validate_and_clean_dataframe(raw, require_target=True)
    assert not errors
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["student_name"] == "Alice Updated"
    assert cleaned.iloc[0]["parental_support"] == "High"
    assert len(warnings) >= 1


def test_ml_training_evaluation_prediction_and_reports(tmp_path: Path) -> None:
    df = generate_sample_dataset(n_students=250, seed=42, save_path=None)
    bundle = train_and_evaluate_models(
        df,
        test_size=0.2,
        random_state=42,
        rf_n_estimators=60,
        rf_max_depth=10,
        save_path=tmp_path / "models.joblib",
    )

    assert bundle["train_size"] == 200
    assert bundle["test_size"] == 50
    metrics = bundle["metrics_df"]
    assert set(metrics["Model"]) == {"Random Forest", "Linear Regression"}
    assert (metrics["R2 Score"] > 0.70).all()
    assert (metrics["MAE"] >= 0).all()
    assert (metrics["RMSE"] >= metrics["MAE"]).all()

    high_student = {
        "study_hours": 7.5,
        "attendance_pct": 96.0,
        "previous_marks": 88.0,
        "assignments_pct": 95.0,
        "sleep_hours": 7.5,
        "extracurricular": "Yes",
        "internet_access": "Yes",
        "parental_support": "High",
    }
    low_student = {
        "study_hours": 1.0,
        "attendance_pct": 45.0,
        "previous_marks": 32.0,
        "assignments_pct": 30.0,
        "sleep_hours": 4.5,
        "extracurricular": "No",
        "internet_access": "No",
        "parental_support": "Low",
    }

    rf_pipe = bundle["pipelines"]["Random Forest"]
    high_res = predict_single_student(rf_pipe, high_student)
    low_res = predict_single_student(rf_pipe, low_student)

    assert high_res["predicted_marks"] > low_res["predicted_marks"]
    assert high_res["risk_level"] == "Low Risk"
    assert low_res["risk_level"] == "High Risk"
    assert len(low_res["recommendations"]) >= 3

    batch_df = pd.DataFrame([high_student, low_student])
    batch_df["student_id"] = ["B1", "B2"]
    batch_df["student_name"] = ["High", "Low"]
    scored = predict_batch(rf_pipe, batch_df)
    assert len(scored) == 2
    assert "predicted_marks" in scored.columns
    assert "risk_level" in scored.columns

    # Risk boundaries
    assert classify_academic_risk(49.9)["risk_level"] == "High Risk"
    assert classify_academic_risk(50.0)["risk_level"] == "Medium Risk"
    assert classify_academic_risk(70.0)["risk_level"] == "Low Risk"

    # Reports
    quality = get_data_quality_report(df)
    eda_df = preprocess_for_eda(df)
    md_report = generate_analysis_report_md(eda_df, quality, bundle)
    assert "Random Forest" in md_report
    assert "Linear Regression" in md_report
    assert "MAE" in md_report

    txt_report = generate_student_report_txt("B1", "High", high_student, high_res, "Random Forest")
    assert "Predicted Marks" in txt_report

    # Visuals render cleanly without raising
    figs = [
        plot_target_distribution(eda_df),
        plot_risk_breakdown(eda_df),
        plot_correlation_heatmap(eda_df),
        plot_feature_vs_target(eda_df, "study_hours"),
        plot_feature_vs_target(eda_df, "parental_support"),
        plot_actual_vs_predicted(bundle["test_predictions_df"], "Random Forest"),
        plot_residuals(bundle["test_predictions_df"], "Linear Regression"),
        plot_feature_importance(bundle["feature_importances"]["Random Forest"], "Random Forest"),
        plot_model_comparison(metrics),
    ]
    for fig in figs:
        plt.close(fig)
