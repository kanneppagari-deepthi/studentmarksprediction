"""Machine Learning training, evaluation, persistence, prediction, and risk assessment."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RISK_HIGH_MAX,
    RISK_MEDIUM_MAX,
    TARGET_COLUMN,
)
from src.preprocessing import build_preprocessor

MODEL_BUNDLE_PATH = MODELS_DIR / "trained_models.joblib"


def classify_academic_risk(predicted_marks: float) -> dict[str, str]:
    """Map predicted marks (0-100) into an academic risk tier with visual metadata."""
    score = float(predicted_marks)
    if score < RISK_HIGH_MAX:
        return {
            "risk_level": "High Risk",
            "badge": "🔴 High Risk",
            "color": "#DC2626",
            "bg_color": "#FEE2E2",
            "summary": "Immediate academic intervention and counselor check-in recommended.",
        }
    if score < RISK_MEDIUM_MAX:
        return {
            "risk_level": "Medium Risk",
            "badge": "🟡 Medium Risk",
            "color": "#D97706",
            "bg_color": "#FEF3C7",
            "summary": "Moderate risk — targeted mentoring and weekly progress tracking advised.",
        }
    return {
        "risk_level": "Low Risk",
        "badge": "🟢 Low Risk",
        "color": "#16A34A",
        "bg_color": "#DCFCE7",
        "summary": "On track for strong academic performance. Encourage continued consistency.",
    }


def generate_student_recommendations(features: dict[str, Any], predicted_marks: float) -> list[str]:
    """Produce actionable, feature-specific study recommendations."""
    recs: list[str] = []

    study_hours = float(features.get("study_hours", 0))
    attendance = float(features.get("attendance_pct", 0))
    assignments = float(features.get("assignments_pct", 0))
    prev_marks = float(features.get("previous_marks", 0))
    sleep_hours = float(features.get("sleep_hours", 7))
    internet = str(features.get("internet_access", "Yes"))
    support = str(features.get("parental_support", "Medium"))

    if attendance < 75:
        recs.append(
            f"Attendance is {attendance:.0f}%. Aim to raise attendance above 85% to avoid missing core lectures."
        )
    if study_hours < 3.5:
        recs.append(
            f"Daily study time ({study_hours:.1f} hrs) is below target. Increase focused study blocks to 4–5 hrs/day."
        )
    if assignments < 75:
        recs.append(
            f"Assignment completion is {assignments:.0f}%. Prioritize timely submissions to boost continuous assessment scores."
        )
    if prev_marks < 55:
        recs.append(
            f"Previous exam marks ({prev_marks:.0f}%) indicate foundational gaps — schedule remedial tutoring on core topics."
        )
    if sleep_hours < 6.0:
        recs.append(
            f"Sleep duration ({sleep_hours:.1f} hrs) is low; target 7–8 hours/night to improve memory retention and focus."
        )
    elif sleep_hours > 9.5:
        recs.append(
            f"Sleep duration ({sleep_hours:.1f} hrs) is high; balancing rest around 7–8 hours may free productive study time."
        )
    if internet == "No":
        recs.append("Limited home internet access: arrange offline study packs or campus library lab hours.")
    if support == "Low" and predicted_marks < RISK_MEDIUM_MAX:
        recs.append("Low external support noted: pair student with peer study groups or faculty office hours.")

    if not recs:
        recs.append("All key academic indicators are healthy. Maintain current study habits and challenge with practice tests.")

    return recs


def _extract_feature_importance(pipeline: Pipeline, model_name: str) -> pd.DataFrame:
    """Aggregate transformed feature importances/coefficients back to original feature columns."""
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    feature_names = list(preprocessor.get_feature_names_out())

    if model_name == "Random Forest":
        raw_scores = estimator.feature_importances_
    else:
        raw_scores = np.abs(estimator.coef_)

    # Aggregate one-hot encoded categorical columns back to their parent feature
    grouped: dict[str, float] = {col: 0.0 for col in FEATURE_COLUMNS}
    for name, score in zip(feature_names, raw_scores):
        clean_name = name.split("__", 1)[-1]
        matched = False
        for num_col in NUMERIC_FEATURES:
            if clean_name == num_col:
                grouped[num_col] += float(score)
                matched = True
                break
        if not matched:
            for cat_col in CATEGORICAL_FEATURES:
                if clean_name.startswith(f"{cat_col}_"):
                    grouped[cat_col] += float(score)
                    break

    total = sum(grouped.values()) or 1.0
    rows = [
        {
            "Feature": FEATURE_LABELS.get(col, col),
            "Raw Column": col,
            "Importance (%)": round((val / total) * 100.0, 2),
        }
        for col, val in grouped.items()
    ]
    return pd.DataFrame(rows).sort_values("Importance (%)", ascending=False).reset_index(drop=True)


def train_and_evaluate_models(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    rf_n_estimators: int = 150,
    rf_max_depth: int | None = 10,
    save_path: Path | None = MODEL_BUNDLE_PATH,
) -> dict[str, Any]:
    """Split data, train Linear Regression and Random Forest pipelines, and evaluate with MAE, RMSE, R2."""
    clean_df = df.dropna(subset=[TARGET_COLUMN]).copy()
    if len(clean_df) < 20:
        raise ValueError("At least 20 student records with valid final marks are required to train models.")

    X = clean_df[FEATURE_COLUMNS]
    y = clean_df[TARGET_COLUMN].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    models_spec = {
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=int(rf_n_estimators),
                        max_depth=rf_max_depth if rf_max_depth and rf_max_depth > 0 else None,
                        random_state=int(random_state),
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Linear Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                ("model", LinearRegression()),
            ]
        ),
    }

    trained_pipelines: dict[str, Pipeline] = {}
    metrics_rows: list[dict[str, Any]] = []
    feature_importances: dict[str, pd.DataFrame] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for model_name, pipeline in models_spec.items():
        pipeline.fit(X_train, y_train)
        y_pred_test = np.clip(pipeline.predict(X_test), 0.0, 100.0)
        y_pred_train = np.clip(pipeline.predict(X_train), 0.0, 100.0)

        mae = float(mean_absolute_error(y_test, y_pred_test))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
        r2 = float(r2_score(y_test, y_pred_test))
        train_r2 = float(r2_score(y_train, y_pred_train))

        trained_pipelines[model_name] = pipeline
        test_predictions[model_name] = y_pred_test
        feature_importances[model_name] = _extract_feature_importance(pipeline, model_name)

        metrics_rows.append(
            {
                "Model": model_name,
                "MAE": round(mae, 3),
                "RMSE": round(rmse, 3),
                "R2 Score": round(r2, 4),
                "Train R2": round(train_r2, 4),
                "Train Rows": int(len(X_train)),
                "Test Rows": int(len(X_test)),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("R2 Score", ascending=False).reset_index(drop=True)
    best_model_name = str(metrics_df.iloc[0]["Model"])

    test_pred_df = pd.DataFrame({"Actual Marks": y_test.values})
    for model_name, preds in test_predictions.items():
        test_pred_df[f"{model_name} Predicted"] = np.round(preds, 2)
        test_pred_df[f"{model_name} Residual"] = np.round(y_test.values - preds, 2)

    bundle = {
        "pipelines": trained_pipelines,
        "metrics_df": metrics_df,
        "best_model_name": best_model_name,
        "feature_importances": feature_importances,
        "test_predictions_df": test_pred_df,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_ratio": float(test_size),
        "random_state": int(random_state),
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, save_path)

    return bundle


def load_saved_models(save_path: Path = MODEL_BUNDLE_PATH) -> dict[str, Any] | None:
    """Load persisted model bundle from disk if available."""
    if save_path.exists():
        return joblib.load(save_path)
    return None


def predict_single_student(pipeline: Pipeline, student_features: dict[str, Any]) -> dict[str, Any]:
    """Predict marks, risk level, and recommendations for one student."""
    row_df = pd.DataFrame([{col: student_features.get(col) for col in FEATURE_COLUMNS}])
    raw_pred = float(pipeline.predict(row_df)[0])
    predicted_marks = round(float(np.clip(raw_pred, 0.0, 100.0)), 2)
    risk = classify_academic_risk(predicted_marks)
    recommendations = generate_student_recommendations(student_features, predicted_marks)

    return {
        "predicted_marks": predicted_marks,
        **risk,
        "recommendations": recommendations,
    }


def predict_batch(pipeline: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """Predict marks and academic risk tiers for a DataFrame of students."""
    features_df = df[FEATURE_COLUMNS].copy()
    preds = np.clip(pipeline.predict(features_df), 0.0, 100.0)

    out_df = df.copy()
    out_df["predicted_marks"] = np.round(preds, 2)
    out_df["risk_level"] = [classify_academic_risk(val)["risk_level"] for val in out_df["predicted_marks"]]
    out_df["risk_summary"] = [classify_academic_risk(val)["summary"] for val in out_df["predicted_marks"]]
    return out_df
