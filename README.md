# 🎓 Student Performance Prediction System

A complete, local end-to-end machine learning web application built with **Python**, **Streamlit**, **Pandas**, **Scikit-learn**, **Matplotlib/Seaborn**, and **SQLite** to analyze student academic cohorts, train & evaluate regression models, predict final marks, and flag at-risk students early — with **zero paid APIs**.

---

## ✨ Key Features

- **5-Page Professional Dashboard**:
  - **Home**: Executive KPIs (cohort size, average marks, high-risk count, best model R²), workflow overview, mark distribution & risk breakdown charts, and recent prediction logs.
  - **Dataset**: Interactive SQLite student registry with search/filtering, manual student entry form, CSV template download, bulk CSV upload with validation, record deletion, and one-click reset to the built-in 300-student sample dataset.
  - **Analysis**:
    - **Preprocessing & Quality Audit**: Column-level missing value audit, duplicate detection, and leakage-safe Scikit-learn `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`).
    - **Exploratory Data Analysis (EDA)**: Descriptive statistics, target distribution, academic risk breakdown, Pearson correlation heatmap, and interactive feature-vs-marks explorer.
    - **Model Training & Evaluation**: Configurable `train_test_split`, hyperparameter controls, side-by-side training of **Random Forest Regressor** and **Linear Regression**, evaluation using **MAE**, **RMSE**, and **R² Score**, actual-vs-predicted & residual diagnostic plots, feature importance charts, and historical SQLite training logs.
  - **Prediction**:
    - **Single Student Prediction**: Interactive form predicting final marks (0–100), comparing Random Forest vs. Linear Regression side-by-side, classifying **Academic Risk** (`High Risk`, `Medium Risk`, `Low Risk`), and generating tailored study recommendations.
    - **Batch CSV Prediction**: Score an entire cohort CSV and inspect risk breakdowns.
    - **Prediction History**: View and export past predictions logged in SQLite.
  - **About**: Architecture, ML methodology, evaluation formulas, and academic risk thresholds.
- **Downloadable Reports**: Export datasets, batch predictions, model evaluation metrics (`.csv`), comprehensive EDA + ML analysis reports (`.md`), and individual student risk reports (`.txt`).
- **100% Local & Free**: Runs completely offline after package installation — no external or paid APIs required.

---

## 📁 Project Structure

```text
.
├── app.py                        # Main Streamlit dashboard entry point
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation & setup instructions
├── data/
│   ├── sample_student_data.csv   # Pre-generated 300-student realistic dataset
│   └── student_performance.db    # SQLite database (auto-created on first run)
├── models/
│   └── trained_models.joblib     # Persisted Scikit-learn pipelines (created after training)
├── src/
│   ├── __init__.py
│   ├── config.py                 # Schema, bounds, paths, and risk thresholds
│   ├── data_generator.py         # Reproducible synthetic student dataset generator
│   ├── database.py               # SQLite CRUD, seeding, and logging helpers
│   ├── preprocessing.py          # CSV validation, quality reports, ColumnTransformer
│   ├── ml_engine.py              # Train/test split, Random Forest & Linear Regression, MAE/RMSE/R2
│   ├── visualizations.py         # Matplotlib & Seaborn EDA and diagnostic charts
│   ├── reports.py                # CSV, Markdown, and TXT report generators
│   └── ui/
│       ├── __init__.py
│       ├── home.py               # Home page
│       ├── dataset_page.py       # Dataset page (Explorer, Manual Entry, CSV Upload)
│       ├── analysis_page.py      # Analysis page (Preprocessing, EDA, Train & Evaluate)
│       ├── prediction_page.py    # Prediction page (Single, Batch CSV, History)
│       └── about_page.py         # About page
└── tests/
    └── test_pipeline.py          # Automated pytest suite
```

---

## 📊 Dataset Schema & Risk Classification

| Column | Type | Description |
| :--- | :--- | :--- |
| `student_id` | String | Unique student identifier (e.g., `STU1001`) |
| `student_name` | String | Full name of the student |
| `study_hours` | Float | Average daily study hours (`0.0 – 16.0`) |
| `attendance_pct` | Float | Class attendance percentage (`0 – 100`) |
| `previous_marks` | Float | Prior exam marks (`0 – 100`) |
| `assignments_pct` | Float | Assignment completion rate (`0 – 100`) |
| `sleep_hours` | Float | Average daily sleep hours (`3.0 – 12.0`) |
| `extracurricular` | Category | `Yes` / `No` |
| `internet_access` | Category | `Yes` / `No` |
| `parental_support` | Category | `Low` / `Medium` / `High` |
| `final_marks` | Float | Target final exam score (`0 – 100`) |

### Academic Risk Tiers
- 🔴 **High Risk**: Predicted marks `< 50.0%` — Immediate academic intervention recommended.
- 🟡 **Medium Risk**: Predicted marks `50.0% – 69.9%` — Targeted mentoring & progress monitoring.
- 🟢 **Low Risk**: Predicted marks `>= 70.0%` — On track for strong academic performance.

---

## 🚀 Setup & Running Instructions

### 1. Choose Your Python Environment

**Option A — Use Existing Anaconda Environment (Recommended if Anaconda is installed):**
If you already have Anaconda with the required packages installed (`C:\Users\kanne\anaconda3\python.exe`), you can run directly using it (`.vscode/settings.json` is preconfigured to point to Anaconda):
```powershell
& "C:\Users\kanne\anaconda3\python.exe" -m streamlit run app.py
```

**Option B — Create and Activate a Virtual Environment:**

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies (if using Option B)
```bash
pip install -r requirements.txt
```

### 3. (Optional) Regenerate the Sample Dataset
The app automatically generates and seeds `data/sample_student_data.csv` into SQLite on first launch, or you can generate it manually:
```bash
python -m src.data_generator
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run app.py
```
Then open the local URL printed in your terminal (typically `http://localhost:8501`).

### 5. Run Automated Tests
```bash
pytest -v
```
