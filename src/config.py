"""Central configuration for the fraud detection pipeline.

Every path is built from the location of this file, so the pipeline can be
started from any working directory. Every estimator and split receives
RANDOM_SEED so that a run can be repeated exactly.
"""

from pathlib import Path

RANDOM_SEED = 2002

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_PATH = DATA_DIR / "creditcard.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
RESULTS_PATH = OUTPUTS_DIR / "evaluation_results.csv"

KAGGLE_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"

TARGET_COLUMN = "Class"
EXPECTED_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]

# Reference numbers from the Kaggle dataset card, used by the audit to check
# whether the local file matches what the card describes.
CARD_ROW_COUNT = 284807
CARD_FRAUD_COUNT = 492

TEST_SIZE = 0.20

LOGREG_MAX_ITER = 2000
HGB_MAX_ITER = 200
ISOFOREST_TREES = 300

# An RBF kernel scales badly with sample size, so the One-Class SVM trains on
# a fixed size random sample of the normal training transactions.
OCSVM_TRAIN_SAMPLE = 20000
OCSVM_NU = 0.01

SUPERVISED_THRESHOLD = 0.5

TOP_V_FEATURES = 6
DEMO_TOP_FEATURES = 3
