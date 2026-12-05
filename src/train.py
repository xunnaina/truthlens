"""
Train and tune the three TF-IDF models. The primary model is Logistic Regression.

Leakage rules followed here:
  * the TF-IDF vocabulary / IDF weights are fitted on the TRAIN split only
  * hyper-parameters are chosen on the VALIDATION split
  * the TEST split is not touched until src/evaluate.py

Run:  python -m src.train
"""
import json
import platform
import time
from datetime import datetime

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import config


def _candidates():
    return {
        "lr": ("C", config.LR_C_GRID,
               lambda v: LogisticRegression(C=v, solver="liblinear", max_iter=1000,
                                            class_weight="balanced", random_state=config.RANDOM_SEED)),
        "svm": ("C", config.SVM_C_GRID,
                lambda v: LinearSVC(C=v, class_weight="balanced", random_state=config.RANDOM_SEED)),
        "nb": ("alpha", config.NB_ALPHA_GRID, lambda v: MultinomialNB(alpha=v)),
    }


def main():
    for p in (config.TRAIN_CSV, config.VAL_CSV):
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run `python -m src.preprocess` first.")
    train = pd.read_csv(config.TRAIN_CSV).dropna(subset=["text_clean"])
    val = pd.read_csv(config.VAL_CSV).dropna(subset=["text_clean"])
    print(f"train={len(train):,}  val={len(val):,}")

    t0 = time.time()
    vec = TfidfVectorizer(**config.TFIDF_PARAMS)
    X_train = vec.fit_transform(train["text_clean"])          # fit on TRAIN only
    X_val = vec.transform(val["text_clean"])
    y_train, y_val = train["label"].values, val["label"].values
    print(f"TF-IDF fitted: vocab={len(vec.vocabulary_):,}  ({time.time() - t0:.0f}s)")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    card = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "n_train": int(len(train)), "n_val": int(len(val)),
        "vocab_size": int(len(vec.vocabulary_)),
        "tfidf_params": {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in config.TFIDF_PARAMS.items()},
        "label_coding": {"1": "misleading (fake)", "0": "genuine (real)"},
        "primary_model": config.PRIMARY_MODEL,
        "models": {},
    }

    for key, (pname, grid, factory) in _candidates().items():
        print(f"\n[{config.MODEL_DISPLAY[key]}] tuning {pname} on validation set")
        log, best = [], None
        for v in grid:
            clf = factory(v).fit(X_train, y_train)
            f1 = f1_score(y_val, clf.predict(X_val))
            log.append({pname: v, "val_f1": round(float(f1), 5)})
            print(f"   {pname}={v:<6} val F1={f1:.4f}")
            if best is None or f1 > best[0]:
                best = (f1, v, clf)
        f1, v, clf = best
        pipe = Pipeline([("tfidf", vec), ("clf", clf)])
        joblib.dump(pipe, config.MODEL_FILES[key], compress=3)
        card["models"][key] = {
            "name": config.MODEL_DISPLAY[key], "tuned_param": pname, "best_value": v,
            "best_val_f1": round(float(f1), 5), "tuning_log": log,
            "file": config.MODEL_FILES[key].name,
        }
        print(f"   -> best {pname}={v}  saved {config.MODEL_FILES[key].name}")

    config.MODEL_CARD_JSON.write_text(json.dumps(card, indent=2))
    print(f"\nModel card written to {config.MODEL_CARD_JSON}")
    print(f"Total time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
