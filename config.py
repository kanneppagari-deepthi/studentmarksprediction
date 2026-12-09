"""Central configuration, schema definitions, and risk thresholds."""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DB_PATH = DATA_DIR / "student_performance.db"
SAMPLE_CSV_PATH = DATA_DIR / "sample_student_data.csv"

# Feature and target schema
ID_COLUMN = "student_id"
NAME_COLUMN = "student_name"
TARGET_COLUMN = "final_marks"

NUMERIC_FEATURES = [
    "study_hours",
    "attendance_pct",
    "previous_marks",
    "assignments_pct",
    "sleep_hours",
]

CATEGORICAL_FEATURES = [
    "extracurricular",
    "internet_access",
    "parental_support",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

REQUIRED_COLUMNS = [ID_COLUMN, NAME_COLUMN] + FEATURE_COLUMNS + [TARGET_COLUMN]

CATEGORICAL_OPTIONS = {
    "extracurricular": ["Yes", "No"],
    "internet_access": ["Yes", "No"],
    "parental_support": ["Low", "Medium", "High"],
}

FEATURE_BOUNDS = {
    "study_hours": (0.0, 16.0, 4.5, 0.5),         # min, max, default, step
    "attendance_pct": (0.0, 100.0, 82.0, 1.0),
    "previous_marks": (0.0, 100.0, 72.0, 1.0),
    "assignments_pct": (0.0, 100.0, 78.0, 1.0),
    "sleep_hours": (3.0, 12.0, 7.0, 0.5),
}

FEATURE_LABELS = {
    "study_hours": "Daily Study Hours",
    "attendance_pct": "Attendance (%)",
    "previous_marks": "Previous Exam Marks (%)",
    "assignments_pct": "Assignment Completion (%)",
    "sleep_hours": "Daily Sleep Hours",
    "extracurricular": "Extracurricular Activities",
    "internet_access": "Reliable Internet Access",
    "parental_support": "Parental Support Level",
    "final_marks": "Final Marks (%)",
}

# Academic risk thresholds based on predicted/actual final marks (0-100)
RISK_HIGH_MAX = 50.0     # < 50.0  -> High Risk (Intervention Needed)
RISK_MEDIUM_MAX = 70.0   # 50-69.9 -> Medium Risk (Monitor Closely)
                         # >= 70.0 -> Low Risk (On Track)

MODEL_NAMES = ["Random Forest", "Linear Regression"]
