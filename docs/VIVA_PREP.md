# Viva & Live-Modification Prep (Rubrics 8, 9, 11)

Every member must be able to do all of this alone. Practise by opening the files below and running the commands.

## A. Trace one input end-to-end (say this aloud)
Input: `"SHOCKING!!! Secret documents PROVE the elites are hiding the truth - share now"`

1. **`app/streamlit_app.py`** – the "Analyze" button calls `predict(text)` from `src/predict.py`.
2. **`validate_input()`** – rejects empty, non-string, no-letters, non-English (ASCII-letter share < 60 %), < 4 words; truncates > 20,000 chars; warns if < 20 words.
3. **`clean_text()`** (`src/preprocess.py`) – removes HTML/URLs/handles/publisher names, lowercases → `"shocking!!! secret documents prove the elites are hiding the truth - share now"`.
4. **`pipeline.predict_proba([cleaned])`** – the saved scikit-learn Pipeline:
   * step `tfidf`: tokenises, drops stop words, builds 1–2-grams, looks each up in the 50k vocabulary, computes TF-IDF, L2-normalises → sparse vector;
   * step `clf`: Logistic Regression computes `z = w·x + b`, `P = sigmoid(z)`.
5. **Verdict** – `P ≥ 0.5` → misleading; confidence = `max(P,1−P)`; `< 0.60` → "Uncertain".
6. **`explain()`** – for each non-zero term: `tfidf_value × weight`; the largest positive / negative values are shown as key terms.
7. **Display** – verdict, metrics, progress bar, warnings, key-term tables.

## B. Likely viva questions (short answers)
| Question | Answer |
|---|---|
| What problem do you solve and for whom? | Screening news text for misleading writing; readers and fact-checkers who must prioritise what to verify. |
| Why ML and not keyword rules? | Misleading style varies across topics and time; rules are brittle, a model learns patterns from ~70k labelled articles. |
| Why Logistic Regression? | Gives a probability, is explainable via weights, trains fast, small file, strong baseline for sparse text. |
| What is TF-IDF? | Word weight = how often in this doc × how rare in the corpus; common words get low weight. |
| What does `C` do? | Inverse regularisation strength: big C → fit training data harder, small C → simpler model. Tuned on validation. |
| Why bigrams? | Capture short phrases ("wake up", "according to") that single words miss. |
| What is the output range? | `P(misleading)` in [0,1]. |
| How did you avoid data leakage? | Dedup before split, overlap assertion, publisher names removed, TF-IDF fitted on train only, tuning on validation, test used once. |
| Why remove "Reuters"? | Otherwise the model learns the publisher, not the writing style. |
| Which metrics and why? | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix; both false positives and false negatives matter. |
| What is precision vs recall here? | Precision: of flagged articles, how many truly misleading. Recall: of all misleading articles, how many were caught. |
| Is the high accuracy trustworthy? | Partly; WELFake has source/style regularities. No second dataset was tested – stated as a limitation. |
| What are the model's errors? | See `results/error_analysis.csv` and the report's error-analysis section (be ready to name a pattern). |
| How do you ensure inference uses the same preprocessing? | Same `clean_text()` function; the vectoriser is inside the saved Pipeline; test `test_inference_preprocessing_matches_training`. |
| How do you know predictions aren't hard-coded? | Output is computed by `predict_proba`; test shows different inputs give different probabilities. |
| What happens on bad input? | `InvalidInputError` with a friendly message (tests in `tests/test_validation.py`). |
| Why not BERT? | Needs GPU, large file, slower, harder to explain; out of scope for the timeline – listed as future work. |
| What would you improve? | Second dataset test, transformer model, probability calibration, claim retrieval, Urdu support. |

## C. Live-modification cheat sheet (where to change what)
| Likely request | Where | What to change |
|---|---|---|
| Change the "Uncertain" threshold | `src/config.py` | `UNCERTAIN_CONFIDENCE` |
| Change decision threshold from 0.5 | `src/predict.py` → `predict()` | `label = int(p >= 0.5)` |
| Show top N terms instead of 8 | `src/config.py` | `TOP_TERMS` |
| Change minimum words accepted | `src/config.py` | `MIN_INPUT_WORDS` |
| Use unigrams only / more features | `src/config.py` | `TFIDF_PARAMS["ngram_range"]`, `["max_features"]`, then `python -m src.train` |
| Change split ratio | `src/config.py` | `TEST_SIZE`, `VAL_SIZE`, then re-run preprocess + train |
| Add a new model (e.g. RandomForest, SGD) | `src/train.py` `_candidates()` + `src/config.py` `MODEL_FILES`, `MODEL_DISPLAY` | add entry, re-run train + evaluate |
| Show character count / sentiment in app | `app/streamlit_app.py` | add `st.metric(...)` using `len(text)` |
| Add a slider for the threshold | `app/streamlit_app.py` | `st.slider` → pass to `predict()` |
| Remove a stop-word list | `src/config.py` | `TFIDF_PARAMS["stop_words"] = None` |
| Add another cleaning step | `src/preprocess.py` `clean_text()` | add a regex; re-run preprocess + train + evaluate |
| Show a new evaluation metric | `src/evaluate.py` | e.g. `from sklearn.metrics import matthews_corrcoef` and add to `row` |

After any change to features/cleaning you **must** re-run: `python -m src.preprocess && python -m src.train && python -m src.evaluate`.

## D. Demo day checklist (each member!)
* Laptop with the project running (missing = −20 %).
* `pip install -r requirements.txt` done, `streamlit run app/streamlit_app.py` opens, model loads.
* Deployed Streamlit Cloud link open in a tab as backup.
* Be ready to paste 2–3 inputs of your own, plus an invalid one (empty, Urdu).
