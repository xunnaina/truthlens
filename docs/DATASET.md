# Dataset Documentation – WELFake

| Item | Detail |
|---|---|
| Name | WELFake (Word Embedding over Linguistic Features for Fake news detection) |
| Authors | P. K. Verma, P. Agrawal, I. Amorim, R. Prodan (IEEE TCSS, 2021, doi:10.1109/TCSS.2021.3068519) |
| Official source | https://zenodo.org/record/4561253 (file `WELFake_Dataset.csv`, ~245 MB) |
| Mirror | https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification |
| Size | 72,134 articles: 35,028 real, 37,106 fake (the CSV file has 78,098 rows; some rows have missing values) |
| Composition | merge of four datasets: Kaggle fake-news, McIntire, Reuters, BuzzFeed Political |

## Columns
| Column | Meaning | Used as |
|---|---|---|
| (unnamed index) | row number | dropped |
| `title` | headline (can be missing) | feature (joined with text) |
| `text` | article body (can be missing) | feature |
| `label` | raw: 0 = fake, 1 = real | **target** (re-coded: 1 = misleading, 0 = genuine) |

## Why this dataset
* Both headline and body → matches the "headline or article" input of the app.
* Merged from several sources → less over-fitting to one publisher than single-source sets.
* Large enough for a proper 70/15/15 split with thousands of test articles.
* Public, citable, documented.

## Preprocessing (implemented in `src/preprocess.py`)
1. Join `title + text`.
2. Remove HTML, URLs, e-mails, @handles, `pic.twitter.com` links; lowercase; collapse whitespace.
3. Remove publisher identifiers (Reuters dateline/name, "Featured image", "Getty Images", "21st Century Wire", …) → prevents *source leakage*.
4. Drop rows with missing label or < 3 words.
5. Drop texts that appear with conflicting labels; keep one copy of exact duplicates.
6. Stratified 70/15/15 split, seed 42, plus assertion that no text appears in two splits.

## Leakage prevention summary (rubric 2)
| Risk | Control |
|---|---|
| Same article in train and test | de-duplication before split + overlap assertion + test `test_no_overlap_between_splits` |
| Model learns the publisher, not the writing | source names and datelines removed + test `test_no_source_names_left_in_cleaned_text` |
| Test information in TF-IDF | vectoriser fitted on train only |
| Tuning on test data | hyper-parameters chosen on validation only |
| Wrong label direction | `src/eda.py` and `src/preprocess.py` check "Reuters share per label" and warn on mismatch |

## Limitations
* Mostly English political news from about 2016–2018.
* Labels partly source-level (article is "fake" because its website is flagged) → some noise.
* Residual stylistic cues of specific outlets may remain.
* Few headline-only examples → short inputs are less reliable.
* Only exact duplicates are removed; near-duplicates (same story, small edits) can remain and may inflate scores slightly.
* No Urdu/other-language content.
