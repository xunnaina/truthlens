"""
Text cleaning (shared by training AND inference) and dataset preparation.

`clean_text` is the single cleaning function used everywhere. The Streamlit
app calls exactly the same function as the training script, so the model never
sees differently-processed text at inference time.

Run:  python -m src.preprocess
"""
import json
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.data_loader import load_raw, to_internal_label

_HTML = re.compile(r"<[^>]+>")
_PIC_TWITTER = re.compile(r"pic\.twitter\.com/\S+", re.I)
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_HANDLE = re.compile(r"@\w+")
# "WASHINGTON (Reuters) - ..." style datelines at the start of an article
_DATELINE = re.compile(r"^[^()\n]{0,60}\((?:reuters|ap|afp)\)\s*[-\u2013\u2014:]*\s*", re.I)
_LEAK = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in config.SOURCE_LEAK_TERMS) + r")\b", re.I
)
_SPACES = re.compile(r"\s+")


def clean_text(raw) -> str:
    """Normalise one document. Returns '' for non-string input."""
    if not isinstance(raw, str):
        return ""
    t = _HTML.sub(" ", raw)
    t = _PIC_TWITTER.sub(" ", t)
    t = _URL.sub(" ", t)
    t = _EMAIL.sub(" ", t)
    t = _HANDLE.sub(" ", t)
    t = _DATELINE.sub("", t.strip())
    t = _LEAK.sub(" ", t)
    t = _SPACES.sub(" ", t).strip().lower()
    return t


def combine_title_text(title, text) -> str:
    title = title if isinstance(title, str) else ""
    text = text if isinstance(text, str) else ""
    return f"{title} {text}".strip()


def n_words(s: str) -> int:
    return len(s.split())


def label_direction_check(df_raw: pd.DataFrame) -> dict:
    """Share of articles mentioning 'Reuters' per raw label (Reuters = real news)."""
    combined = (df_raw["title"].fillna("") + " " + df_raw["text"].fillna(""))
    has = combined.str.contains("reuters", case=False, regex=False)
    share = has.groupby(df_raw["label_raw"]).mean().to_dict()
    s0, s1 = share.get(0, 0.0), share.get(1, 0.0)
    likely_label_1_is_real = s1 > s0
    return {
        "reuters_share_label0": float(s0),
        "reuters_share_label1": float(s1),
        "data_suggests_label1_is_real": bool(likely_label_1_is_real),
        "config_says_label1_is_real": bool(config.RAW_LABEL_1_IS_REAL),
        "consistent": bool(likely_label_1_is_real == config.RAW_LABEL_1_IS_REAL),
    }


def build_dataset() -> dict:
    df = load_raw()
    stats = {"raw_rows": int(len(df))}
    stats["null_title"] = int(df["title"].isna().sum())
    stats["null_text"] = int(df["text"].isna().sum())
    stats["null_label"] = int(df["label_raw"].isna().sum())

    check = label_direction_check(df.dropna(subset=["label_raw"]))
    stats["label_direction_check"] = check
    if not check["consistent"]:
        print("\n" + "!" * 70)
        print("WARNING: label coding in config.py looks WRONG for this CSV.")
        print(f"  Reuters share: label0={check['reuters_share_label0']:.3f}  "
              f"label1={check['reuters_share_label1']:.3f}")
        print("  Flip RAW_LABEL_1_IS_REAL in src/config.py and re-run.")
        print("!" * 70 + "\n")

    df = df.dropna(subset=["label_raw"])
    df = df[df["label_raw"].isin([0, 1])].copy()
    df["label"] = to_internal_label(df["label_raw"])

    df["raw_text"] = [combine_title_text(a, b) for a, b in zip(df["title"], df["text"])]
    df["text_clean"] = df["raw_text"].map(clean_text)
    df["n_words"] = df["text_clean"].map(n_words)

    before = len(df)
    df = df[df["n_words"] >= config.MIN_WORDS]
    stats["dropped_too_short"] = int(before - len(df))

    # ---- leakage prevention 1: same text with conflicting labels -> drop all copies
    nunique = df.groupby("text_clean")["label"].transform("nunique")
    stats["dropped_conflicting_duplicates"] = int((nunique > 1).sum())
    df = df[nunique == 1]

    # ---- leakage prevention 2: exact duplicates -> keep one copy (so the same
    # article can never be in both train and test)
    before = len(df)
    df = df.drop_duplicates(subset="text_clean", keep="first")
    stats["dropped_exact_duplicates"] = int(before - len(df))

    df = df.reset_index(drop=True)
    stats["clean_rows"] = int(len(df))
    stats["class_counts"] = {
        "genuine(0)": int((df["label"] == 0).sum()),
        "misleading(1)": int((df["label"] == 1).sum()),
    }
    stats["words_mean"] = float(df["n_words"].mean())
    stats["words_median"] = float(df["n_words"].median())

    # ---- stratified 70 / 15 / 15 split
    train_val, test = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df["label"], random_state=config.RANDOM_SEED
    )
    val_fraction = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_fraction, stratify=train_val["label"],
        random_state=config.RANDOM_SEED,
    )

    # ---- leakage prevention 3: verify there is no overlap between splits
    s_tr, s_va, s_te = set(train["text_clean"]), set(val["text_clean"]), set(test["text_clean"])
    assert not (s_tr & s_te), "LEAKAGE: train/test overlap"
    assert not (s_tr & s_va), "LEAKAGE: train/val overlap"
    assert not (s_va & s_te), "LEAKAGE: val/test overlap"

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    keep = ["title", "text_clean", "label", "n_words"]
    train[keep].to_csv(config.TRAIN_CSV, index=False)
    val[keep].to_csv(config.VAL_CSV, index=False)
    # the test file also keeps the un-cleaned text so the tests can verify that
    # inference-time preprocessing reproduces training-time preprocessing
    test[keep + ["raw_text"]].to_csv(config.TEST_CSV, index=False)

    stats["split_sizes"] = {"train": len(train), "val": len(val), "test": len(test)}
    stats["split_class_balance_misleading"] = {
        "train": float(train["label"].mean()),
        "val": float(val["label"].mean()),
        "test": float(test["label"].mean()),
    }
    stats["random_seed"] = config.RANDOM_SEED

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.DATASET_STATS_JSON.write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    s = build_dataset()
    print(json.dumps(s, indent=2))
    print(f"\nSaved train/val/test to {config.DATA_PROCESSED}")
