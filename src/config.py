"""
Configuration settings for the Credit Card Fraud Detection project.
"""

from pathlib import Path

# ============================================================================
# PATH CONFIGURATION
# ============================================================================

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Artifacts directories
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
METRICS_DIR = ARTIFACTS_DIR / "metrics"

# Dataset file
DATASET_PATH = RAW_DATA_DIR / "creditcard.csv"

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

# Feature columns (V1-V28 are PCA transformed, Time and Amount are original)
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]  # V1 to V28
ORIGINAL_FEATURES = ["Time", "Amount"]
ALL_FEATURES = ORIGINAL_FEATURES + PCA_FEATURES
TARGET_COLUMN = "Class"

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Random seed for reproducibility
RANDOM_STATE = 42

# Train/Test split ratio
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

# Cross-validation folds
CV_FOLDS = 5

# ============================================================================
# MODEL HYPERPARAMETERS
# ============================================================================

# Logistic Regression
LOGISTIC_REGRESSION_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "solver": "lbfgs",
}

# Random Forest
RANDOM_FOREST_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# XGBoost
XGBOOST_PARAMS = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "scale_pos_weight": 577,  # Ratio of negative to positive samples (99.83/0.17)
    "random_state": RANDOM_STATE,
    "use_label_encoder": False,
    "eval_metric": "logloss",
}

# ============================================================================
# SMOTE CONFIGURATION
# ============================================================================

SMOTE_PARAMS = {
    "sampling_strategy": 0.5,  # Ratio of minority to majority after resampling
    "random_state": RANDOM_STATE,
    "k_neighbors": 5,
}

# ============================================================================
# EVALUATION THRESHOLDS
# ============================================================================

# Default classification threshold
CLASSIFICATION_THRESHOLD = 0.5

# Target metrics (for validation)
TARGET_ACCURACY = 0.95
TARGET_PRECISION = 0.92
TARGET_RECALL = 0.94
TARGET_F1 = 0.93
TARGET_ROC_AUC = 0.95
