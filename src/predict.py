"""
Inference: input validation + prediction + explanation.
Used by the Streamlit app and by the tests, so both exercise the same code path.
"""
from dataclasses import dataclass, field
from functools import lru_cache

import joblib
import numpy as np

from src import config
from src.preprocess import clean_text, n_words


class InvalidInputError(ValueError):
    """Raised when the user's input cannot be analysed (message is user-facing)."""


@dataclass
class Prediction:
    label: int                   # 1 = misleading, 0 = genuine (threshold 0.5)
    verdict: str                 # "Likely Misleading" / "Likely Genuine" / "Uncertain"
    p_misleading: float
    confidence: float            # max(p, 1-p)
    n_words: int
    model_key: str
    misleading_terms: list = field(default_factory=list)   # [(term, weight), ...]
    genuine_terms: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


# ---------------------------------------------------------------- validation
def validate_input(text):
    """Return (stripped_text, warnings) or raise InvalidInputError."""
    if text is None or not isinstance(text, str):
        raise InvalidInputError("Please enter some text (a headline or an article).")
    text = text.strip()
    if not text:
        raise InvalidInputError("The input is empty. Paste a news headline or article first.")

    letters = [c for c in text if c.isalpha()]
    if not letters:
        raise InvalidInputError("The input contains no letters - please enter real text.")
    ascii_ratio = sum(c.isascii() for c in letters) / len(letters)
    if ascii_ratio < config.MIN_ENGLISH_RATIO:
        raise InvalidInputError(
            "TruthLens was trained on English news only. "
            "Please enter English text (other languages are not supported)."
        )

    warnings = []
    if len(text) > config.MAX_INPUT_CHARS:
        text = text[: config.MAX_INPUT_CHARS]
        warnings.append(f"Input was longer than {config.MAX_INPUT_CHARS:,} characters and was truncated.")

    words = n_words(text)
    if words < config.MIN_INPUT_WORDS:
        raise InvalidInputError(
            f"The input is too short ({words} words). Enter at least {config.MIN_INPUT_WORDS} words."
        )
    if words < config.SHORT_INPUT_WORDS:
        warnings.append(
            "Short input: the model was trained mostly on full articles, so headline-only "
            "predictions are less reliable."
        )
    return text, warnings


# ---------------------------------------------------------------- model
@lru_cache(maxsize=4)
def load_model(key: str = config.PRIMARY_MODEL):
    path = config.MODEL_FILES[key]
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {path.name}. Run `python -m src.train` first."
        )
    return joblib.load(path)


def _term_weights(pipe):
    """Per-term weight towards the 'misleading' class (positive = misleading)."""
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "coef_"):
        return clf.coef_[0]
    if hasattr(clf, "feature_log_prob_"):          # Naive Bayes
        return clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    return None


def _p_misleading(pipe, cleaned: str) -> float:
    if hasattr(pipe, "predict_proba"):
        return float(pipe.predict_proba([cleaned])[0][1])
    score = float(pipe.decision_function([cleaned])[0])   # LinearSVC: approximate via sigmoid
    return float(1.0 / (1.0 + np.exp(-score)))


def explain(pipe, cleaned: str, top_k: int = config.TOP_TERMS):
    """Terms in THIS input that pushed the prediction towards each class."""
    weights = _term_weights(pipe)
    if weights is None:
        return [], []
    vec = pipe.named_steps["tfidf"]
    X = vec.transform([cleaned])
    idx = X.nonzero()[1]
    if len(idx) == 0:
        return [], []
    contrib = np.asarray(X[0, idx].todense()).ravel() * weights[idx]
    names = vec.get_feature_names_out()[idx]
    order = np.argsort(contrib)
    mis = [(names[i], float(contrib[i])) for i in order[::-1] if contrib[i] > 0][:top_k]
    gen = [(names[i], float(contrib[i])) for i in order if contrib[i] < 0][:top_k]
    return mis, gen


def predict(text, model_key: str = config.PRIMARY_MODEL, top_k: int = config.TOP_TERMS) -> Prediction:
    text, warnings = validate_input(text)
    cleaned = clean_text(text)                      # SAME function as in training
    if n_words(cleaned) < config.MIN_WORDS:
        raise InvalidInputError(
            "After removing links, tags and source names there is not enough text left to analyse."
        )
    pipe = load_model(model_key)
    p = _p_misleading(pipe, cleaned)
    label = int(p >= 0.5)
    confidence = max(p, 1 - p)
    if confidence < config.UNCERTAIN_CONFIDENCE:
        verdict = "Uncertain"
    else:
        verdict = config.LABEL_NAMES[label]
    mis, gen = explain(pipe, cleaned, top_k)
    return Prediction(
        label=label, verdict=verdict, p_misleading=p, confidence=confidence,
        n_words=n_words(text), model_key=model_key,
        misleading_terms=mis, genuine_terms=gen, warnings=warnings,
    )
