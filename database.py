"""SQLite persistence layer for student records, prediction history, and model evaluation logs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DB_PATH, REQUIRED_COLUMNS, SAMPLE_CSV_PATH
from src.data_generator import generate_sample_dataset


def _get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create database tables if they do not exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT UNIQUE NOT NULL,
                student_name TEXT NOT NULL,
                study_hours REAL,
                attendance_pct REAL,
                previous_marks REAL,
                assignments_pct REAL,
                sleep_hours REAL,
                extracurricular TEXT,
                internet_access TEXT,
                parental_support TEXT,
                final_marks REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                student_name TEXT,
                model_used TEXT NOT NULL,
                predicted_marks REAL NOT NULL,
                risk_level TEXT NOT NULL,
                input_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                mae REAL NOT NULL,
                rmse REAL NOT NULL,
                r2 REAL NOT NULL,
                train_size INTEGER NOT NULL,
                test_size INTEGER NOT NULL,
                trained_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def seed_sample_data_if_empty(db_path: Path = DB_PATH, sample_csv: Path = SAMPLE_CSV_PATH) -> int:
    """Populate the students table from the sample dataset if currently empty."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    if count > 0:
        return count

    if not sample_csv.exists():
        df = generate_sample_dataset(save_path=sample_csv)
    else:
        df = pd.read_csv(sample_csv)

    return bulk_insert_students(df, db_path=db_path, replace_existing=False)


def get_all_students(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load all student records into a Pandas DataFrame."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        df = pd.read_sql_query(
            f"SELECT {', '.join(REQUIRED_COLUMNS)}, created_at FROM students ORDER BY id ASC",
            conn,
        )
    return df


def insert_student(record: dict[str, Any], db_path: Path = DB_PATH) -> None:
    """Insert or update a single student record by student_id."""
    init_db(db_path)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO students (
                student_id, student_name, study_hours, attendance_pct,
                previous_marks, assignments_pct, sleep_hours,
                extracurricular, internet_access, parental_support,
                final_marks, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET
                student_name=excluded.student_name,
                study_hours=excluded.study_hours,
                attendance_pct=excluded.attendance_pct,
                previous_marks=excluded.previous_marks,
                assignments_pct=excluded.assignments_pct,
                sleep_hours=excluded.sleep_hours,
                extracurricular=excluded.extracurricular,
                internet_access=excluded.internet_access,
                parental_support=excluded.parental_support,
                final_marks=excluded.final_marks,
                created_at=excluded.created_at
            """,
            (
                str(record["student_id"]).strip(),
                str(record["student_name"]).strip(),
                _to_float_or_none(record.get("study_hours")),
                _to_float_or_none(record.get("attendance_pct")),
                _to_float_or_none(record.get("previous_marks")),
                _to_float_or_none(record.get("assignments_pct")),
                _to_float_or_none(record.get("sleep_hours")),
                _to_str_or_none(record.get("extracurricular")),
                _to_str_or_none(record.get("internet_access")),
                _to_str_or_none(record.get("parental_support")),
                float(record["final_marks"]),
                now,
            ),
        )
        conn.commit()


def bulk_insert_students(
    df: pd.DataFrame,
    db_path: Path = DB_PATH,
    replace_existing: bool = False,
) -> int:
    """Bulk upsert student rows from a DataFrame into SQLite."""
    init_db(db_path)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    rows = []
    for idx, row in df.iterrows():
        sid = str(row.get("student_id", f"STU{2000 + idx}")).strip()
        sname = str(row.get("student_name", f"Student {idx + 1}")).strip()
        final_val = row.get("final_marks")
        if pd.isna(final_val):
            continue
        rows.append(
            (
                sid,
                sname,
                _to_float_or_none(row.get("study_hours")),
                _to_float_or_none(row.get("attendance_pct")),
                _to_float_or_none(row.get("previous_marks")),
                _to_float_or_none(row.get("assignments_pct")),
                _to_float_or_none(row.get("sleep_hours")),
                _to_str_or_none(row.get("extracurricular")),
                _to_str_or_none(row.get("internet_access")),
                _to_str_or_none(row.get("parental_support")),
                float(final_val),
                now,
            )
        )

    with _get_connection(db_path) as conn:
        if replace_existing:
            conn.execute("DELETE FROM students")
        conn.executemany(
            """
            INSERT INTO students (
                student_id, student_name, study_hours, attendance_pct,
                previous_marks, assignments_pct, sleep_hours,
                extracurricular, internet_access, parental_support,
                final_marks, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET
                student_name=excluded.student_name,
                study_hours=excluded.study_hours,
                attendance_pct=excluded.attendance_pct,
                previous_marks=excluded.previous_marks,
                assignments_pct=excluded.assignments_pct,
                sleep_hours=excluded.sleep_hours,
                extracurricular=excluded.extracurricular,
                internet_access=excluded.internet_access,
                parental_support=excluded.parental_support,
                final_marks=excluded.final_marks,
                created_at=excluded.created_at
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def delete_student(student_id: str, db_path: Path = DB_PATH) -> bool:
    """Delete a student record by student_id."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
        conn.commit()
        return cur.rowcount > 0


def reset_to_sample_data(db_path: Path = DB_PATH, sample_csv: Path = SAMPLE_CSV_PATH) -> int:
    """Restore the students table back to the built-in sample dataset."""
    if not sample_csv.exists():
        df = generate_sample_dataset(save_path=sample_csv)
    else:
        df = pd.read_csv(sample_csv)
    return bulk_insert_students(df, db_path=db_path, replace_existing=True)


def log_prediction(
    student_id: str,
    student_name: str,
    model_used: str,
    predicted_marks: float,
    risk_level: str,
    input_features: dict[str, Any],
    db_path: Path = DB_PATH,
) -> None:
    """Persist a prediction event to the predictions history table."""
    init_db(db_path)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                student_id, student_name, model_used, predicted_marks,
                risk_level, input_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                student_name,
                model_used,
                round(float(predicted_marks), 2),
                risk_level,
                json.dumps(input_features),
                now,
            ),
        )
        conn.commit()


def get_predictions_history(limit: int = 100, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Retrieve recent predictions from SQLite."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT id, student_id, student_name, model_used, predicted_marks, risk_level, created_at "
            "FROM predictions ORDER BY id DESC LIMIT ?",
            conn,
            params=(limit,),
        )


def log_model_run(
    model_name: str,
    mae: float,
    rmse: float,
    r2: float,
    train_size: int,
    test_size: int,
    db_path: Path = DB_PATH,
) -> None:
    """Record a model training & evaluation run in SQLite."""
    init_db(db_path)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_runs (
                model_name, mae, rmse, r2, train_size, test_size, trained_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (model_name, round(mae, 4), round(rmse, 4), round(r2, 4), int(train_size), int(test_size), now),
        )
        conn.commit()


def get_model_runs(limit: int = 50, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Retrieve historical model training runs from SQLite."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT id, model_name, mae, rmse, r2, train_size, test_size, trained_at "
            "FROM model_runs ORDER BY id DESC LIMIT ?",
            conn,
            params=(limit,),
        )


def _to_float_or_none(val: Any) -> float | None:
    if val is None or pd.isna(val) or str(val).strip() == "":
        return None
    return float(val)


def _to_str_or_none(val: Any) -> str | None:
    if val is None or pd.isna(val) or str(val).strip() == "":
        return None
    return str(val).strip()
