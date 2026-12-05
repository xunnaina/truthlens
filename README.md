# TruthLens – Fake News Detection
AI2002 Artificial Intelligence · Semester Project Fall 2026 · **Path A (Software-Based)**

Paste a news headline or article → TruthLens predicts whether its language is **likely misleading** or **likely genuine**,
shows its confidence, and lists the terms that drove the decision.

| | |
|---|---|
| Dataset | WELFake (72,134 labelled English news articles) |
| Model | TF-IDF (1–2-grams, 50k terms) + Logistic Regression (primary); Linear SVM and Naive Bayes for comparison |
| App | Streamlit (`app/streamlit_app.py`) |
| Group | [[GROUP NO]] – [[NAME 1]] ([[ROLL]]), [[NAME 2]] ([[ROLL]]), [[NAME 3]] ([[ROLL]]) |
| Live app | [[STREAMLIT CLOUD URL]] |

## Folder structure
```
truthlens/
├── app/streamlit_app.py        # Streamlit application (3 tabs: Analyze / Performance / About)
├── src/
│   ├── config.py               # all paths, parameters, thresholds
│   ├── data_loader.py          # read WELFake + label mapping
│   ├── preprocess.py           # clean_text(), leakage control, 70/15/15 split
│   ├── eda.py                  # exploratory plots + label sanity check
│   ├── train.py                # TF-IDF + LR / SVM / NB, tuning on validation
│   ├── evaluate.py             # metrics, plots, error analysis on the test set
│   ├── predict.py              # input validation, prediction, explanation
│   ├── run_tests.py            # runs pytest and saves results/test_evidence.txt
│   ├── build_report.py         # fills the report with real numbers
│   ├── make_pipeline_diagram.py
│   ├── run_pipeline.py         # runs everything above in order
│   └── make_submission_zip.py  # builds the zip for GCR
├── tests/                      # pytest suite (representative, invalid, boundary, consistency, leakage)
├── data/raw/                   # put WELFake_Dataset.csv here (git-ignored)
├── data/processed/             # train/val/test CSVs (generated)
├── models/                     # trained pipelines (.joblib) + model_card.json
├── results/                    # metrics, plots, error analysis, test evidence, pipeline diagram
├── report/                     # REPORT_TEMPLATE.md -> TruthLens_Report.md
├── docs/                       # ALGORITHM.md, DATASET.md, VIVA_PREP.md
├── DEPLOYMENT.md               # Streamlit Community Cloud steps
├── RUBRIC_CHECKLIST.md         # every rubric line -> where it is covered
└── requirements.txt
```

## Setup
```bash
python -m venv venv
venv\Scripts\activate            # Windows      (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```
Download `WELFake_Dataset.csv` into `data/raw/` (see `data/raw/README.md`).

## Run everything
```bash
python -m src.run_pipeline
```
or step by step (all commands from the repo root):
```bash
python -m src.eda                  # 1. look at the data, CHECK the label message it prints
python -m src.preprocess           # 2. clean, de-duplicate, split
python -m src.train                # 3. train + tune 3 models
python -m src.evaluate             # 4. test-set metrics, plots, error analysis
python -m src.make_pipeline_diagram
python -m src.run_tests            # 5. tests + evidence file
python -m src.build_report         # 6. report/TruthLens_Report.md with real numbers
streamlit run app/streamlit_app.py # 7. the app
```

## Train in Kaggle
Use [`notebooks/TruthLens_Kaggle_Training.ipynb`](./notebooks/TruthLens_Kaggle_Training.ipynb) when you need to train in Kaggle.
Attach WELFake_Dataset.csv as a Kaggle input and enable Internet so the notebook can fetch this repository and install
the app's pinned scikit-learn version. Run all cells, then download `truthlens_kaggle_artifacts.zip` from the notebook
outputs. Extract the model and model card into `models/` in this project; they are required for app inference.

The trained primary model is available at `models/pipeline_lr.joblib`, with its training details in
`models/model_card.json`. Its held-out test accuracy is 95.98% and F1 is 0.9629; see `results/metrics.csv`
for the comparison models and additional metrics. Keep scikit-learn at the pinned version (`1.6.1`) when loading
the saved model.

## Troubleshooting
| Problem | Fix |
|---|---|
| `MemoryError` in `src.train` | in `src/config.py` set `TFIDF_PARAMS["ngram_range"] = (1, 1)` and `max_features` to 30000, re-run |
| Warning: label coding mismatch | flip `RAW_LABEL_1_IS_REAL` in `src/config.py`, re-run from `src.preprocess` |
| Tests skipped | train first (`python -m src.train`); skipped model tests do not count as evidence |
| `No module named src` | run commands from the repo root with `python -m ...` |

## Report
`python -m src.build_report` writes `report/TruthLens_Report.md`. Fill the remaining `[[...]]` placeholders
(names, roll numbers, error-reading paragraph, app URL), then convert:
```bash
pandoc report/TruthLens_Report.md -o report/TruthLens_Report.docx --resource-path=report
```
(or paste into Word / export to PDF). Images are referenced from `results/`.

## Submission
```bash
python -m src.make_submission_zip --group <your group number>
```
Creates `Group<N>_TruthLens.zip` next to the project folder (excludes raw/processed data). Only ONE member uploads it to GCR.
See `RUBRIC_CHECKLIST.md` before submitting.

## Responsible-use note
TruthLens judges writing patterns, **not facts**. Use it as a prompt to verify, not as proof.
