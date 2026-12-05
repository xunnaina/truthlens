---
title: "TruthLens - Fake News Detection"
subtitle: "AI2002 Artificial Intelligence - Semester Project, Fall 2026 (Path A: Software-Based)"
---

**Group No.:** [[GROUP NO]]  **Section:** [[SECTION]]

| Member | Name | Roll No. |
|---|---|---|
| 1 | [[NAME 1]] | [[ROLL 1]] |
| 2 | [[NAME 2]] | [[ROLL 2]] |
| 3 | [[NAME 3 or delete row]] | [[ROLL 3]] |

**Live application:** [[STREAMLIT CLOUD URL]]  **Source code:** [[GITHUB URL or "see zip"]]

---

## 1. Problem Statement

Readers are exposed to far more headlines, articles and forwarded stories than anyone can fact-check by hand. Misleading
stories spread faster than corrections, and fact-checking organisations have to decide which of the thousands of claims
they receive deserve attention first. TruthLens addresses a narrow, measurable version of this problem:

> **Given the text of a news headline or article, predict whether its language is likely to be misleading or genuine,
> and report how confident the prediction is.**

| Element | Definition |
|---|---|
| **Input** | English news headline or article text (4 to 20,000 characters) |
| **Output** | Verdict (*Likely Misleading* / *Likely Genuine* / *Uncertain*), probability, confidence, and the key terms that drove the decision |
| **Learning task** | Binary text classification (supervised learning) |

## 2. Real-World Justification

* **Users:** (a) everyday readers and students who want a quick credibility check before sharing a story; (b) fact-checkers
  and moderators who must triage a large queue and verify the most suspicious items first.
* **Practical need:** manual verification does not scale. A model that scores text in milliseconds lets humans spend their
  time on the stories most likely to be misleading.
* **Why Machine Learning (not rules):** misleading writing has no fixed signature. Sensational vocabulary, emotional
  framing, unusual punctuation and sourcing patterns differ across topics and change over time, so hand-written keyword
  rules are brittle. A model trained on tens of thousands of labelled examples learns these patterns statistically.
* **Intended use and non-use:** TruthLens is a *screening aid*. It judges writing patterns and **does not verify facts**;
  its output should prompt verification, never replace it.

## 3. Selected Path

**Path A - Software-Based.** The core of the system is a Machine Learning classifier (TF-IDF + Logistic Regression),
deployed through a Streamlit application that covers the complete flow: input, model execution and presentation of the
result. No hardware is used and the project is not a mixture of Paths A and B.

## 4. Objectives

1. Build a leakage-free preprocessing pipeline for the WELFake dataset.
2. Train and compare three classical text classifiers and select a primary model with justification.
3. Evaluate on an unseen test set with accuracy, precision, recall, F1, ROC-AUC, confusion matrix and error analysis.
4. Deploy an interactive Streamlit application with input validation and understandable explanations.
5. Test with representative, invalid and boundary inputs and keep the evidence.

## 5. Dataset

**Source.** WELFake (Verma et al., *IEEE Transactions on Computational Social Systems*, 2021;
doi:10.1109/TCSS.2021.3068519), distributed on Zenodo (https://zenodo.org/record/4561253) and Kaggle. It merges four
public news datasets (Kaggle, McIntire, Reuters and BuzzFeed Political) to reduce over-fitting to any single source.

**Features and target.** Each record has a `title`, a `text` body and a binary `label`. TruthLens joins title and body
into one document. The target is coded internally as **1 = misleading (fake)** and **0 = genuine (real)**; the raw file's
coding (0 = fake, 1 = real) was verified with a sanity check (articles mentioning "Reuters", a genuine-news agency,
cluster under the real label) and mapped accordingly.

**Dataset statistics after preprocessing**

{{DATASET_STATS_TABLE}}

**Preprocessing**

1. Join title and text; remove HTML tags, URLs, e-mail addresses, @handles and `pic.twitter.com` links; lowercase;
   collapse whitespace.
2. **Source-leakage removal:** strip agency datelines such as "WASHINGTON (Reuters) -" and publisher tags (Reuters,
   "Featured image", "Getty Images", "21st Century Wire", ...). Without this the model could score highly simply by
   learning *which publisher wrote the article* instead of *how it is written*.
3. Drop rows with fewer than three words after cleaning and rows with a missing label.
4. **Duplicate handling:** drop texts that appear with conflicting labels and keep one copy of exact duplicates.
5. **Stratified split 70 / 15 / 15** (train / validation / test, fixed seed 42), then an automatic assertion that
   no text appears in two splits.
6. TF-IDF vocabulary and IDF weights are **fitted on the training split only**.

**Data limitations.** (i) Mostly English political news from roughly 2016-2018, so topic and time coverage is narrow;
(ii) labels come from the source datasets (often source-level labelling: an article is "fake" because its website is
flagged), so some label noise exists; (iii) residual publisher style cues may remain after cleaning; (iv) most records
are full articles, so short headline-only inputs are under-represented.

## 6. Methodology

### 6.1 System architecture / pipeline

![TruthLens pipeline](../results/pipeline_diagram.png)

*Figure 1 - Offline training pipeline (top) and live inference pipeline (bottom). The same `clean_text()` function is
used in both, so the model sees identically-processed text in training and in the app.*

### 6.2 Algorithm description

**Feature extraction - TF-IDF.** Every document becomes a sparse vector with one entry per vocabulary term:
`tfidf(t, d) = (1 + ln tf(t, d)) x ln((1 + N) / (1 + df(t))) + 1`, then L2-normalised. Terms frequent in a document but
rare across the corpus get high weight; ubiquitous words get low weight. We use unigrams and bigrams, the 50,000 most
frequent terms, `min_df=3`, `max_df=0.9`, English stop-word removal and sub-linear term frequency (vocabulary size
actually used: {{VOCAB_SIZE}}).

**Primary classifier - Logistic Regression.** It computes a score `z = w . x + b` and converts it to a probability
`P(misleading | x) = 1 / (1 + e^(-z))`. Training minimises the L2-regularised log-loss
`-sum[y ln p + (1-y) ln(1-p)] + (1/2C) ||w||^2`, where `C` (best value {{BEST_C}}, chosen on the validation set)
controls regularisation strength. Classes are weighted as "balanced". A document is labelled *misleading* when
`P >= 0.5`; if the confidence `max(P, 1-P)` is below 0.60 the app reports *Uncertain*.

**Why this algorithm for this use case.**

* *Input/output fit:* sparse, high-dimensional text vectors in; a calibrated probability out - exactly what a screening
  tool needs so users can see how sure the model is.
* *Interpretability:* each learned weight belongs to a word or phrase, so the app can show *which terms* pushed the
  result. A fact-checker will not trust an unexplained score.
* *Efficiency and deployment:* trains in minutes on a CPU and predicts in milliseconds, so it runs on free Streamlit
  Community Cloud with a model file of a few MB.
* *Strong baseline:* linear models on TF-IDF are well known to perform very well on topical text classification with
  tens of thousands of samples.

**Comparison models.** *Linear SVM* (maximum-margin classifier; no native probability, so the app uses LR) and
*Multinomial Naive Bayes* (probabilistic baseline assuming independent word counts). Deep models such as BERT are
discussed under future work.

### 6.3 Hyper-parameter tuning (validation set)

{{TUNING_TABLE}}

## 7. Implementation Details

| Component | File |
|---|---|
| Configuration (paths, parameters, thresholds) | `src/config.py` |
| Loading + label mapping | `src/data_loader.py` |
| Cleaning, leakage control, splitting | `src/preprocess.py` |
| Exploratory analysis | `src/eda.py` |
| Training + tuning | `src/train.py` |
| Evaluation, error analysis | `src/evaluate.py` |
| Validation, prediction, explanation | `src/predict.py` |
| Streamlit application | `app/streamlit_app.py` |
| Automated tests | `tests/`, `src/run_tests.py` |

Python, scikit-learn {{SKLEARN}}, pandas, matplotlib and Streamlit were used. The trained object is a scikit-learn
`Pipeline` (TF-IDF + classifier) saved with joblib, so vectorisation at inference is identical to training. The app
validates input, calls `predict()`, and explains the result by multiplying each TF-IDF value in the input with its
Logistic Regression weight to list the terms contributing most to each class. Predictions are produced by the model at
run time; nothing is hard-coded.

## 8. Testing

**Strategy.** The automated suite (pytest) covers five areas:

1. **Representative inputs** - ten varied texts (wire-style reports, sports, science, sensational posts, health
   claims, conspiracy style, a short headline) must yield a valid verdict, probabilities in [0, 1] and confidence
   consistent with the label.
2. **Invalid / boundary inputs** - empty and whitespace-only text, `None` and non-string values, digits-only,
   punctuation-only and emoji-only text, non-English (Urdu) text, three words (rejected) versus four words (accepted
   with a warning), 100,000-character input (truncated with a warning), URL-only input.
3. **Consistency** - the same input twice gives identical output; different inputs give different probabilities
   (proves the output is not hard-coded).
4. **Preprocessing consistency** - `predict(raw_text)` equals the pipeline's probability on training-style cleaned text.
5. **Leakage / data integrity** - no overlap between train, validation and test; labels binary; no source names left.

{{TEST_SUMMARY}}

## 9. Results

### 9.1 Quantitative results (unseen test set, {{N_TEST}} articles)

{{METRICS_TABLE}}

{{BEST_MODEL_SENTENCE}} The primary model's training accuracy exceeds its test accuracy by {{PRIMARY_GAP}} percentage
points, which indicates how much it over-fits.

![Confusion matrix](../results/confusion_matrix_lr.png)
![Model comparison](../results/model_comparison.png)
![ROC curves](../results/roc_curves.png)

**Interpretation.** Precision measures how many articles flagged as misleading really were; recall measures how many
misleading articles were caught. For a screening tool both matter: low recall lets misinformation through, low precision
wastes reviewers' time and wrongly flags honest outlets. F1 balances the two and ROC-AUC shows ranking quality
independent of the 0.5 threshold.

### 9.2 What the model learned

![Top features](../results/top_features.png)

{{TOP_TERMS}}

### 9.3 Error analysis

{{ERROR_SUMMARY}}

**Accuracy by article length**

{{LENGTH_TABLE}}

![Accuracy by length](../results/accuracy_by_length.png)

**Reading the errors.** [[WRITE 3-4 SENTENCES after opening results/error_analysis.csv: what do the most confident
false positives and false negatives have in common? e.g. satire, opinion pieces, very short texts, unusual topics]]

## 10. Limitations

* Detects **writing patterns**, not factual truth; a carefully written false story can pass and a sensational true story
  can be flagged.
* High scores on WELFake partly reflect source and style regularities of this particular data; performance on other
  outlets, topics, languages or later events is expected to be lower. No cross-dataset test was run.
* Mostly 2016-2018 English political news; newer events and vocabulary are unseen.
* Short headline-only inputs are less reliable (see accuracy-by-length table); the app warns the user.
* Bag-of-words ignores word order beyond bigrams and cannot understand sarcasm or context.
* Labels are partly source-level and may contain noise; near-duplicate articles (not only exact copies) may exist across splits.

## 11. Conclusion and Future Work

TruthLens demonstrates a complete, deployable machine-learning workflow: a leakage-aware preprocessing pipeline, a
justified and tuned TF-IDF + Logistic Regression classifier, evaluation on unseen data with error analysis, and a
Streamlit application that explains its output and handles invalid input. The primary model reached
**{{PRIMARY_ACC}} accuracy and F1 {{PRIMARY_F1}}** on the held-out test set.

Future work: evaluate on a second dataset (e.g. ISOT, LIAR) to measure generalisation; fine-tune a transformer such as
DistilBERT; add a claim-retrieval step to cross-check facts; calibrate the probabilities; support Urdu text.

## References

1. P. K. Verma, P. Agrawal, I. Amorim, R. Prodan, "WELFake: Word Embedding Over Linguistic Features for Fake News
   Detection," *IEEE Trans. Computational Social Systems*, 2021. doi:10.1109/TCSS.2021.3068519.
2. WELFake dataset, Zenodo: https://doi.org/10.5281/zenodo.4561253
3. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR* 12, 2011.
4. Streamlit documentation: https://docs.streamlit.io
