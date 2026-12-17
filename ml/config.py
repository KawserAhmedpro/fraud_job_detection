"""Central configuration, paths, and schema constants for JobShield AI ML pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "fake_job_postings.csv"

ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
SPLITS_DIR = ARTIFACTS_DIR / "splits"

EDA_STATS_PATH = ARTIFACTS_DIR / "eda_stats.json"
SPLIT_MANIFEST_PATH = SPLITS_DIR / "split_manifest.json"
DEV_CV_FOLDS_PATH = SPLITS_DIR / "dev_cv_folds.json"
CV_COMPARISON_JSON_PATH = ARTIFACTS_DIR / "cv_comparison.json"
CV_COMPARISON_CSV_PATH = ARTIFACTS_DIR / "cv_comparison.csv"
CV_OOF_PATH = ARTIFACTS_DIR / "cv_oof_predictions.csv"

TUNING_SUMMARY_PATH = ARTIFACTS_DIR / "tuning_summary.json"
TUNING_RESULTS_CSV_PATH = ARTIFACTS_DIR / "tuning_results.csv"
CALIBRATION_OOF_PATH = ARTIFACTS_DIR / "calibrated_oof_predictions.csv"

DETAILED_MODEL_PATH = ARTIFACTS_DIR / "detailed_model_pipeline.joblib"
QUICK_MODEL_PATH = ARTIFACTS_DIR / "quick_model_pipeline.joblib"
MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
METRICS_SUMMARY_PATH = ARTIFACTS_DIR / "metrics_summary.json"
MODEL_VERSION = "1.0.0"

RANDOM_SEED = 42
TEST_N_SPLITS = 5  # ~20% held-out test fold via StratifiedGroupKFold
CV_N_SPLITS = 5    # 5-fold StratifiedGroupKFold on development set only

ID_COLUMN = "job_id"
TARGET_COLUMN = "fraudulent"

TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]

CATEGORICAL_COLUMNS = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]

BINARY_COLUMNS = [
    "telecommuting",
    "has_company_logo",
    "has_questions",
]

OPTIONAL_TEXT_META_COLUMNS = [
    "location",
    "department",
    "salary_range",
]

ALL_EXPECTED_COLUMNS = (
    [ID_COLUMN]
    + ["title", "location", "department", "salary_range", "company_profile",
       "description", "requirements", "benefits"]
    + BINARY_COLUMNS
    + CATEGORICAL_COLUMNS
    + [TARGET_COLUMN]
)
