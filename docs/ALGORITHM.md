# Algorithm Notes (Rubric 3: algorithm understanding)

## 1. What goes in, what comes out
| | |
|---|---|
| Input | one string: headline or article (English) |
| After cleaning | lowercase text without URLs, HTML, handles, publisher names |
| After TF-IDF | one sparse vector of length ≤ 50,000 (one number per vocabulary term) |
| Classifier output | `P(misleading)` between 0 and 1 |
| App output | verdict + probability + confidence + key terms |

## 2. TF-IDF (feature extraction)
* **TF** – how often a term appears in this document (we use `1 + ln(tf)` so ten repeats are not ten times as important).
* **IDF** – `ln((1+N)/(1+df)) + 1`; rare terms score high, common terms low.
* **TF × IDF**, then each vector is L2-normalised (length 1) so long and short articles are comparable.
* **n-grams (1,2)** capture short phrases such as "wake up" or "according to".

| Parameter | Value | Meaning |
|---|---|---|
| `ngram_range` | (1, 2) | single words and word pairs |
| `max_features` | 50,000 | keep most frequent terms only (limits memory, reduces noise) |
| `min_df` | 3 | drop terms in < 3 documents (typos, rare names) |
| `max_df` | 0.9 | drop terms in > 90 % of documents (no information) |
| `sublinear_tf` | True | `1 + ln(tf)` |
| `stop_words` | english | remove "the", "of", ... |

## 3. Logistic Regression (primary classifier)
* Score: `z = w·x + b` (w = one weight per term, learned).
* Probability: `P = 1 / (1 + e^(−z))` (sigmoid squashes z to 0–1).
* Decision: misleading if `P ≥ 0.5`. App reports **Uncertain** if `max(P,1−P) < 0.60`.
* Training: minimise log-loss + L2 penalty `(1/2C)‖w‖²` with the `liblinear` solver. Large `C` = weak regularisation (fit training data harder); small `C` = strong regularisation (simpler model).
* `class_weight="balanced"` gives both classes equal importance even if one is slightly larger.
* **Reading the weights:** positive weight → term pushes towards *misleading*; negative → *genuine*. The app multiplies each term's TF-IDF value in the user's text by its weight to show the terms that mattered for *this* input.

## 4. Why this algorithm for this use case
1. **Output is a probability** – a screening tool must say how sure it is.
2. **Explainable** – every weight is tied to a word, so users and fact-checkers can see *why*.
3. **Fast and small** – CPU training in minutes, prediction in milliseconds, model file of a few MB → fits free Streamlit Community Cloud.
4. **Right tool for the data** – with ~70k labelled documents and sparse text features, linear models are a standard, strong baseline.

## 5. Comparison models (and why they are not primary)
| Model | How it works | Why not primary |
|---|---|---|
| Linear SVM | finds the hyperplane with the largest margin between classes | no native probability, so no confidence score for the user |
| Multinomial Naive Bayes | multiplies per-word class likelihoods assuming words are independent | independence assumption is unrealistic; usually slightly weaker |
| (Future) DistilBERT | neural network pre-trained on huge text; understands context | needs GPU to train, large file (~250 MB), slower, harder to explain, over budget for this timeline |

## 6. Why training must be done in this order (leakage)
1. Clean → remove duplicates → split.
2. Fit TF-IDF on **train only** (if IDF were computed on test text, test information would leak into training).
3. Tune `C` on **validation**.
4. Touch the **test** set once, in `evaluate.py`.
