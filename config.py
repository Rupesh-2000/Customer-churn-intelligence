"""Central configuration for the Customer Churn Prediction & Retention Intelligence project."""

from pathlib import Path

# Project Root & Directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATABASE_DIR = BASE_DIR / "database"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure key directories exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, DATABASE_DIR, MODELS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# File Paths
DEFAULT_RAW_DATA_PATH = RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_telco_churn.csv"
DATABASE_PATH = DATABASE_DIR / "churn_intelligence.db"
DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"
SCHEMA_PATH = DATABASE_DIR / "schema.sql"

MODEL_ARTIFACT_PATH = MODELS_DIR / "best_churn_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.json"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"

# Reproducibility & Modeling
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

# Default Risk Thresholds (adjustable in dashboard)
DEFAULT_LOW_RISK_THRESHOLD = 0.30
DEFAULT_HIGH_RISK_THRESHOLD = 0.60

# Expected Schema Columns
REQUIRED_FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# UI Theme Constants
COLOR_PALETTE = {
    "primary": "#1E3A8A",
    "secondary": "#0F766E",
    "accent": "#2563EB",
    "low_risk": "#10B981",
    "medium_risk": "#F59E0B",
    "high_risk": "#EF4444",
    "neutral": "#64748B",
    "bg_card": "#F8FAFC",
}
