"""Model + inference tests (need the trained model)."""
import json
import math

import pandas as pd
import pytest

from src import config
from src.predict import InvalidInputError, load_model, predict
from src.preprocess import clean_text

SAMPLES = json.loads((config.ROOT / "tests" / "sample_inputs.json").read_text())


@pytest.mark.parametrize("sample", SAMPLES, ids=[s["id"] for s in SAMPLES])
def test_representative_inputs_give_valid_output(model_available, sample):
    r = predict(sample["text"])
    assert r.label in (0, 1)
    assert r.verdict in ("Likely Genuine", "Likely Misleading", "Uncertain")
    assert 0.0 <= r.p_misleading <= 1.0
    assert 0.5 <= r.confidence <= 1.0
    assert math.isclose(r.confidence, max(r.p_misleading, 1 - r.p_misleading))
    assert (r.label == 1) == (r.p_misleading >= 0.5)


def test_outputs_are_consistent_across_repeated_calls(model_available):
    a = predict(SAMPLES[0]["text"])
    b = predict(SAMPLES[0]["text"])
    assert a.p_misleading == b.p_misleading
    assert a.verdict == b.verdict


def test_predictions_are_real_not_hardcoded(model_available):
    """Different inputs must give different probabilities (output is not constant)."""
    probs = {round(predict(s["text"]).p_misleading, 6) for s in SAMPLES}
    assert len(probs) >= 5


def test_explanation_terms_come_from_the_input(model_available):
    r = predict(SAMPLES[1]["text"])
    cleaned = clean_text(SAMPLES[1]["text"])
    for term, _ in r.misleading_terms + r.genuine_terms:
        assert all(tok in cleaned for tok in term.split())


def test_url_only_input_is_rejected_after_cleaning(model_available):
    with pytest.raises(InvalidInputError):
        predict("https://example.com/a/b https://example.com/c https://x.org/y https://z.org/q")


def test_inference_preprocessing_matches_training(model_available, processed_available):
    """predict(raw_text) must equal pipeline.predict_proba(training-time cleaned text)."""
    test = pd.read_csv(config.TEST_CSV).dropna(subset=["raw_text", "text_clean"])
    test = test[test["n_words"] >= config.SHORT_INPUT_WORDS].sample(15, random_state=0)
    pipe = load_model(config.PRIMARY_MODEL)
    for raw, cleaned in zip(test["raw_text"], test["text_clean"]):
        raw = raw[: config.MAX_INPUT_CHARS]
        expected = pipe.predict_proba([clean_text(raw)])[0][1]
        assert math.isclose(predict(raw).p_misleading, expected, rel_tol=1e-9)


def test_accuracy_on_unseen_test_samples_via_predict(model_available, processed_available):
    test = pd.read_csv(config.TEST_CSV).dropna(subset=["raw_text"])
    test = test[test["n_words"] >= config.SHORT_INPUT_WORDS].sample(300, random_state=1)
    correct = sum(predict(r).label == y for r, y in zip(test["raw_text"], test["label"]))
    acc = correct / len(test)
    print(f"accuracy through predict(): {acc:.3f}")
    assert acc >= 0.85
