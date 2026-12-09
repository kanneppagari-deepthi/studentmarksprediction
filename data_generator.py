"""Realistic synthetic student dataset generator for out-of-the-box training and demo."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import SAMPLE_CSV_PATH


FIRST_NAMES = [
    "Aarav", "Ananya", "Liam", "Emma", "Noah", "Olivia", "Sophia", "Ethan",
    "Maya", "Lucas", "Aria", "Mason", "Zara", "Elijah", "Nadia", "Rohan",
    "Priya", "Daniel", "Chloe", "Vikram", "Elena", "Caleb", "Meera", "Owen",
    "Isla", "Kabir", "Hannah", "Leo", "Sneha", "Julian",
]

LAST_NAMES = [
    "Sharma", "Patel", "Johnson", "Williams", "Brown", "Garcia", "Miller",
    "Davis", "Martinez", "Lopez", "Verma", "Nair", "Singh", "Chen", "Kim",
    "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Reddy", "Das", "Clark",
    "Lewis", "Walker", "Hall", "Young", "King", "Wright", "Scott",
]


def generate_sample_dataset(
    n_students: int = 300,
    seed: int = 42,
    save_path: Path | None = SAMPLE_CSV_PATH,
) -> pd.DataFrame:
    """Generate a realistic student performance dataset with natural correlations and slight missingness."""
    rng = np.random.default_rng(seed)

    student_ids = [f"STU{1001 + i}" for i in range(n_students)]
    student_names = [
        f"{FIRST_NAMES[i % len(FIRST_NAMES)]} {LAST_NAMES[(i * 7 + 3) % len(LAST_NAMES)]}"
        for i in range(n_students)
    ]

    # Core latent academic motivation factor creates realistic multi-feature correlations
    motivation = rng.normal(0.0, 1.15, n_students)

    study_hours = np.clip(4.2 + 1.8 * motivation + rng.normal(0, 1.0, n_students), 0.5, 11.5)
    attendance_pct = np.clip(73.0 + 13.5 * motivation + rng.normal(0, 7.0, n_students), 30.0, 100.0)
    previous_marks = np.clip(62.0 + 14.5 * motivation + rng.normal(0, 7.5, n_students), 18.0, 98.0)
    assignments_pct = np.clip(67.0 + 14.0 * motivation + rng.normal(0, 8.0, n_students), 15.0, 100.0)
    sleep_hours = np.clip(6.9 + rng.normal(0, 1.05, n_students), 4.0, 10.0)

    extracurricular = rng.choice(["Yes", "No"], size=n_students, p=[0.48, 0.52])
    internet_access = rng.choice(["Yes", "No"], size=n_students, p=[0.84, 0.16])
    parental_support = rng.choice(["Low", "Medium", "High"], size=n_students, p=[0.22, 0.48, 0.30])

    # Non-linear + linear effects on final_marks so both Linear Regression and Random Forest learn real patterns
    support_bonus = np.where(parental_support == "High", 4.5, np.where(parental_support == "Medium", 1.5, -2.5))
    internet_bonus = np.where(internet_access == "Yes", 2.0, -2.5)
    extra_bonus = np.where(extracurricular == "Yes", 1.2, 0.0)
    # Optimal sleep around 7-8 hours; severe sleep deprivation (<5.5h) hurts performance
    sleep_effect = -1.1 * ((sleep_hours - 7.5) ** 2) + 1.5

    raw_marks = (
        -2.0
        + 2.60 * study_hours
        + 0.22 * attendance_pct
        + 0.40 * previous_marks
        + 0.16 * assignments_pct
        + support_bonus
        + internet_bonus
        + extra_bonus
        + sleep_effect
        + rng.normal(0, 3.6, n_students)
    )
    final_marks = np.round(np.clip(raw_marks, 15.0, 99.5), 1)

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "student_name": student_names,
            "study_hours": np.round(study_hours, 1),
            "attendance_pct": np.round(attendance_pct, 1),
            "previous_marks": np.round(previous_marks, 1),
            "assignments_pct": np.round(assignments_pct, 1),
            "sleep_hours": np.round(sleep_hours, 1),
            "extracurricular": extracurricular,
            "internet_access": internet_access,
            "parental_support": parental_support,
            "final_marks": final_marks,
        }
    )

    # Inject a small, realistic amount of missing feature values (~1.5% across selected rows) to demonstrate preprocessing
    missing_indices_study = rng.choice(n_students, size=4, replace=False)
    missing_indices_sleep = rng.choice(n_students, size=4, replace=False)
    missing_indices_support = rng.choice(n_students, size=3, replace=False)
    df.loc[missing_indices_study, "study_hours"] = np.nan
    df.loc[missing_indices_sleep, "sleep_hours"] = np.nan
    df.loc[missing_indices_support, "parental_support"] = np.nan

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


if __name__ == "__main__":
    generated = generate_sample_dataset()
    print(f"Generated {len(generated)} rows at {SAMPLE_CSV_PATH}")
