"""Data-split integrity: no leakage between train / val / test."""
import pandas as pd

from src import config


def _load():
    return (pd.read_csv(config.TRAIN_CSV), pd.read_csv(config.VAL_CSV), pd.read_csv(config.TEST_CSV))


def test_no_overlap_between_splits(processed_available):
    tr, va, te = _load()
    assert not (set(tr["text_clean"]) & set(te["text_clean"]))
    assert not (set(tr["text_clean"]) & set(va["text_clean"]))
    assert not (set(va["text_clean"]) & set(te["text_clean"]))


def test_labels_are_binary_and_no_empty_text(processed_available):
    for df in _load():
        assert set(df["label"].unique()) <= {0, 1}
        assert df["text_clean"].notna().all()
        assert (df["n_words"] >= config.MIN_WORDS).all()


def test_classes_reasonably_balanced_in_every_split(processed_available):
    for df in _load():
        assert 0.3 <= df["label"].mean() <= 0.7


def test_no_source_names_left_in_cleaned_text(processed_available):
    tr, _, _ = _load()
    assert not tr["text_clean"].str.contains("reuters", regex=False).any()
