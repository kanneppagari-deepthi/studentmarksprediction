"""Matplotlib and Seaborn visualization helpers for EDA and ML diagnostics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    FEATURE_LABELS,
    NUMERIC_FEATURES,
    RISK_HIGH_MAX,
    RISK_MEDIUM_MAX,
    TARGET_COLUMN,
)
from src.ml_engine import classify_academic_risk

sns.set_theme(style="whitegrid", palette="deep")

PALETTE_PRIMARY = "#2563EB"
PALETTE_SECONDARY = "#0EA5E9"
RISK_COLORS = {
    "High Risk": "#DC2626",
    "Medium Risk": "#D97706",
    "Low Risk": "#16A34A",
}


def plot_target_distribution(df: pd.DataFrame) -> plt.Figure:
    """Histogram + KDE of final marks with academic risk threshold markers."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    marks = df[TARGET_COLUMN].dropna()

    sns.histplot(marks, bins=20, kde=True, color=PALETTE_PRIMARY, alpha=0.65, ax=ax)
    ax.axvline(RISK_HIGH_MAX, color="#DC2626", linestyle="--", linewidth=1.8, label=f"High Risk Cutoff ({RISK_HIGH_MAX:.0f}%)")
    ax.axvline(RISK_MEDIUM_MAX, color="#D97706", linestyle="--", linewidth=1.8, label=f"Low Risk Cutoff ({RISK_MEDIUM_MAX:.0f}%)")

    ax.set_title("Distribution of Student Final Marks", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Final Marks (%)", fontsize=10)
    ax.set_ylabel("Number of Students", fontsize=10)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    return fig


def plot_risk_breakdown(df: pd.DataFrame, score_col: str = TARGET_COLUMN) -> plt.Figure:
    """Bar chart showing student counts across High, Medium, and Low academic risk tiers."""
    risks = df[score_col].dropna().apply(lambda x: classify_academic_risk(x)["risk_level"])
    order = ["High Risk", "Medium Risk", "Low Risk"]
    counts = risks.value_counts().reindex(order, fill_value=0)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    colors = [RISK_COLORS[tier] for tier in order]
    bars = ax.bar(order, counts.values, color=colors, width=0.55, edgecolor="none")

    total = max(int(counts.sum()), 1)
    for bar, count in zip(bars, counts.values):
        pct = count / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.max() * 0.02, 0.5),
            f"{int(count)} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Academic Risk Tier Breakdown", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Students", fontsize=10)
    ax.set_ylim(0, max(counts.max() * 1.18, 5))
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Annotated Pearson correlation heatmap for numeric features and final marks."""
    cols = [c for c in NUMERIC_FEATURES + [TARGET_COLUMN] if c in df.columns]
    corr = df[cols].corr()
    labels = [FEATURE_LABELS.get(c, c) for c in cols]

    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.6,
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=25, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()
    return fig


def plot_feature_vs_target(df: pd.DataFrame, feature_col: str) -> plt.Figure:
    """Scatter with trendline for numeric features, or boxplot for categorical features."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    label = FEATURE_LABELS.get(feature_col, feature_col)

    if feature_col in NUMERIC_FEATURES:
        sub = df[[feature_col, TARGET_COLUMN]].dropna()
        sns.regplot(
            data=sub,
            x=feature_col,
            y=TARGET_COLUMN,
            scatter_kws={"alpha": 0.6, "color": PALETTE_PRIMARY, "s": 36},
            line_kws={"color": "#DC2626", "linewidth": 2},
            ax=ax,
        )
        ax.set_title(f"{label} vs Final Marks", fontsize=13, fontweight="bold", pad=12)
    else:
        sub = df[[feature_col, TARGET_COLUMN]].dropna()
        sns.boxplot(data=sub, x=feature_col, y=TARGET_COLUMN, hue=feature_col, palette="Set2", legend=False, ax=ax)
        sns.stripplot(data=sub, x=feature_col, y=TARGET_COLUMN, color="#1E293B", alpha=0.35, size=3.5, ax=ax)
        ax.set_title(f"Final Marks by {label}", fontsize=13, fontweight="bold", pad=12)

    ax.set_xlabel(label, fontsize=10)
    ax.set_ylabel("Final Marks (%)", fontsize=10)
    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(test_pred_df: pd.DataFrame, model_name: str) -> plt.Figure:
    """Scatter plot of actual vs predicted test marks with ideal y=x reference line."""
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    actual = test_pred_df["Actual Marks"]
    predicted = test_pred_df[f"{model_name} Predicted"]

    ax.scatter(actual, predicted, alpha=0.72, color=PALETTE_PRIMARY, edgecolors="white", linewidth=0.5, s=48)
    lims = [min(actual.min(), predicted.min(), 0), max(actual.max(), predicted.max(), 100)]
    ax.plot(lims, lims, "--", color="#DC2626", linewidth=1.8, label="Ideal Fit (Actual = Predicted)")

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(f"{model_name}: Actual vs Predicted Marks", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Actual Final Marks (%)", fontsize=10)
    ax.set_ylabel("Predicted Final Marks (%)", fontsize=10)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    return fig


def plot_residuals(test_pred_df: pd.DataFrame, model_name: str) -> plt.Figure:
    """Residual error plot against predicted marks."""
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    predicted = test_pred_df[f"{model_name} Predicted"]
    residuals = test_pred_df[f"{model_name} Residual"]

    ax.scatter(predicted, residuals, alpha=0.72, color=PALETTE_SECONDARY, edgecolors="white", linewidth=0.5, s=48)
    ax.axhline(0, color="#DC2626", linestyle="--", linewidth=1.8, label="Zero Error")

    ax.set_title(f"{model_name}: Residual Error Distribution", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Marks (%)", fontsize=10)
    ax.set_ylabel("Residual (Actual − Predicted)", fontsize=10)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    return fig


def plot_feature_importance(importance_df: pd.DataFrame, model_name: str) -> plt.Figure:
    """Horizontal bar chart of feature importances (%)."""
    sorted_df = importance_df.sort_values("Importance (%)", ascending=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    bars = ax.barh(sorted_df["Feature"], sorted_df["Importance (%)"], color=PALETTE_PRIMARY, height=0.6)
    for bar, val in zip(bars, sorted_df["Importance (%)"]):
        ax.text(
            bar.get_width() + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlim(0, max(sorted_df["Importance (%)"].max() * 1.18, 10))
    ax.set_title(f"{model_name}: Feature Importance", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Relative Contribution (%)", fontsize=10)
    fig.tight_layout()
    return fig


def plot_model_comparison(metrics_df: pd.DataFrame) -> plt.Figure:
    """Side-by-side comparison of MAE, RMSE, and R2 Score across models."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))

    # Error metrics (lower is better)
    err_melted = metrics_df.melt(id_vars="Model", value_vars=["MAE", "RMSE"], var_name="Metric", value_name="Score")
    sns.barplot(data=err_melted, x="Metric", y="Score", hue="Model", palette=[PALETTE_PRIMARY, "#10B981"], ax=axes[0])
    axes[0].set_title("Prediction Error (Lower is Better)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Error (Marks)", fontsize=9.5)
    axes[0].set_xlabel("")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2f", fontsize=8.5, padding=2)

    # R2 score (higher is better)
    sns.barplot(data=metrics_df, x="Model", y="R2 Score", hue="Model", palette=[PALETTE_PRIMARY, "#10B981"], legend=False, ax=axes[1])
    axes[1].set_title("Explained Variance R² (Higher is Better)", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("R² Score", fontsize=9.5)
    axes[1].set_xlabel("")
    axes[1].set_ylim(0, 1.08)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.3f", fontsize=9, padding=2)

    fig.tight_layout()
    return fig
