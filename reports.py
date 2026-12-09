"""Downloadable CSV, Markdown, and text report generators."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.config import FEATURE_LABELS, TARGET_COLUMN
from src.ml_engine import classify_academic_risk


def _df_to_markdown(df: pd.DataFrame, include_index: bool = False) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without external dependencies."""
    temp = df.reset_index() if include_index else df.copy()
    headers = [str(col) for col in temp.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in temp.iterrows():
        vals = [str(row[col]) for col in temp.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert any DataFrame to UTF-8 CSV bytes for Streamlit download buttons."""
    return df.to_csv(index=False).encode("utf-8")


def generate_analysis_report_md(
    df: pd.DataFrame,
    quality_report: dict[str, Any],
    training_bundle: dict[str, Any] | None = None,
) -> str:
    """Build a comprehensive Markdown evaluation & EDA report."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Student Performance Prediction System — Analysis Report",
        f"**Generated:** {generated_at}",
        "",
        "## 1. Dataset Overview",
        f"- **Total Student Records:** {quality_report['total_rows']}",
        f"- **Total Columns:** {quality_report['total_columns']}",
        f"- **Missing Feature Cells (Handled by Pipeline):** {quality_report['total_missing']}",
        f"- **Duplicate Student IDs:** {quality_report['duplicate_ids']}",
        "",
    ]

    if not df.empty and TARGET_COLUMN in df.columns:
        marks = df[TARGET_COLUMN].dropna()
        risks = marks.apply(lambda m: classify_academic_risk(m)["risk_level"]).value_counts()
        lines.extend(
            [
                "## 2. Target & Academic Risk Summary",
                f"- **Average Final Marks:** {marks.mean():.2f}%",
                f"- **Median Final Marks:** {marks.median():.2f}%",
                f"- **Std. Deviation:** {marks.std():.2f}%",
                f"- **Min / Max Marks:** {marks.min():.1f}% / {marks.max():.1f}%",
                f"- **High Risk (< 50%):** {int(risks.get('High Risk', 0))} students",
                f"- **Medium Risk (50–69.9%):** {int(risks.get('Medium Risk', 0))} students",
                f"- **Low Risk (>= 70%):** {int(risks.get('Low Risk', 0))} students",
                "",
            ]
        )

    numeric_summary = quality_report.get("numeric_summary")
    if isinstance(numeric_summary, pd.DataFrame) and not numeric_summary.empty:
        lines.append("## 3. Numeric Feature Statistics")
        lines.append(_df_to_markdown(numeric_summary, include_index=True))
        lines.append("")

    if training_bundle is not None:
        metrics_df: pd.DataFrame = training_bundle["metrics_df"]
        best_model = training_bundle["best_model_name"]
        lines.extend(
            [
                "## 4. Machine Learning Model Evaluation",
                f"- **Train/Test Split:** {training_bundle['train_size']} train / {training_bundle['test_size']} test "
                f"({training_bundle['test_ratio'] * 100:.0f}% test split)",
                f"- **Best Performing Model:** {best_model}",
                f"- **Trained At:** {training_bundle['trained_at']}",
                "",
                _df_to_markdown(metrics_df, include_index=False),
                "",
                f"### Feature Importance ({best_model})",
                _df_to_markdown(training_bundle["feature_importances"][best_model], include_index=False),
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## 4. Machine Learning Model Evaluation",
                "_Models have not been trained yet in this session._",
                "",
            ]
        )

    return "\n".join(lines)


def generate_student_report_txt(
    student_id: str,
    student_name: str,
    features: dict[str, Any],
    prediction_result: dict[str, Any],
    model_used: str,
) -> str:
    """Build an individual student prediction & academic risk report."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "==============================================================",
        "       STUDENT PERFORMANCE & ACADEMIC RISK REPORT             ",
        "==============================================================",
        f"Generated At    : {generated_at}",
        f"Student ID      : {student_id}",
        f"Student Name    : {student_name}",
        f"Model Used      : {model_used}",
        "--------------------------------------------------------------",
        f"Predicted Marks : {prediction_result['predicted_marks']:.2f} / 100.00",
        f"Academic Risk   : {prediction_result['risk_level']}",
        f"Assessment      : {prediction_result['summary']}",
        "--------------------------------------------------------------",
        "INPUT PROFILE:",
    ]
    for key, val in features.items():
        label = FEATURE_LABELS.get(key, key)
        lines.append(f"  - {label:<28}: {val}")

    lines.append("--------------------------------------------------------------")
    lines.append("RECOMMENDED ACTIONS:")
    for idx, rec in enumerate(prediction_result.get("recommendations", []), start=1):
        lines.append(f"  {idx}. {rec}")
    lines.append("==============================================================")
    return "\n".join(lines)
