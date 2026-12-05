"""
Central configuration for TruthLens.
Every path, hyper-parameter and threshold lives here so the training code,
the evaluation code, the tests and the Streamlit app all use the same values.
"""
from pathlib import Path

# ----------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
EDA_DIR = RESULTS_DIR / "eda"
REPORT_DIR = ROOT / "report"

RAW_CSV = DATA_RAW / "WELFake_Dataset.csv"
TRAIN_CSV = DATA_PROCESSED / "train.csv"
VAL_CSV = DATA_PROCESSED / "val.csv"
TEST_CSV = DATA_PROCESSED / "test.csv"
DATASET_STATS_JSON = RESULTS_DIR / "dataset_stats.json"

# ----------------------------------------------------------------- data
RANDOM_SEED = 42
TEST_SIZE = 0.15          # 15 % of rows -> unseen test set
VAL_SIZE = 0.15           # 15 % of rows -> validation set (hyper-parameter tuning)
MIN_WORDS = 3             # rows with fewer words (after cleaning) are dropped

# Label coding in the RAW WELFake file.
# Zenodo / paper: 0 = fake, 1 = real.  Some Kaggle posts claim the opposite.
# `python -m src.eda` prints a sanity check (share of "Reuters" articles per label).
# If it says label 1 is FAKE, set this to False.
RAW_LABEL_1_IS_REAL = True

# Internal coding used everywhere after preprocessing:
#   1 = misleading (fake)   0 = genuine (real)
LABEL_NAMES = {0: "Likely Genuine", 1: "Likely Misleading"}

# ----------------------------------------------------------------- features
TFIDF_PARAMS = dict(
    ngram_range=(1, 2),       # unigrams + bigrams (if you hit a MemoryError, use (1, 1))
    max_features=50_000,      # keep the 50k most frequent terms
    min_df=3,                 # ignore terms appearing in < 3 documents
    max_df=0.9,               # ignore terms appearing in > 90 % of documents
    sublinear_tf=True,        # use 1 + log(tf) instead of raw tf
    stop_words="english",
    strip_accents="unicode",
)

# Words that identify the *publisher* rather than the *content*. Removing them
# prevents the model from simply learning "Reuters = real" (label leakage).
SOURCE_LEAK_TERMS = [
    "reuters", "featured image", "getty images", "21st century wire",
    "21wire", "image via", "photo via",
]

# ----------------------------------------------------------------- models
PRIMARY_MODEL = "lr"
MODEL_FILES = {
    "lr": MODELS_DIR / "pipeline_lr.joblib",
    "svm": MODELS_DIR / "pipeline_svm.joblib",
    "nb": MODELS_DIR / "pipeline_nb.joblib",
}
MODEL_DISPLAY = {
    "lr": "TF-IDF + Logistic Regression (primary)",
    "svm": "TF-IDF + Linear SVM",
    "nb": "TF-IDF + Multinomial Naive Bayes",
}
MODEL_CARD_JSON = MODELS_DIR / "model_card.json"

# Hyper-parameter grids (tuned on the validation set, never on the test set)
LR_C_GRID = [0.5, 1, 2, 5, 10, 20]
SVM_C_GRID = [0.05, 0.1, 0.5, 1]
NB_ALPHA_GRID = [0.05, 0.1, 0.3, 1.0]

# ----------------------------------------------------------------- inference
MIN_INPUT_WORDS = 4          # below this the app refuses to predict
SHORT_INPUT_WORDS = 20       # below this the app warns that reliability is lower
MAX_INPUT_CHARS = 20_000     # longer inputs are truncated
MIN_ENGLISH_RATIO = 0.60     # share of ASCII letters required (model is English-only)
UNCERTAIN_CONFIDENCE = 0.60  # confidence below this -> verdict "Uncertain"
TOP_TERMS = 8                # key terms shown per class in the app
