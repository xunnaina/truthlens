# Rubric Checklist – AI2002 Path A (135 marks)

Legend: ✅ done in the repo · ▶ you run a command · ✍ you fill something in

| # | Criterion (marks) | Where it is covered | Status |
|---|---|---|---|
| 1 | **Problem definition (6)** – specific problem, user & need, input/output/objectives | Report §1–4, README | ✅ text written · ✍ names |
| 2 | **Dataset & preprocessing (8)** – source, features/target, preprocessing, split & leakage | `docs/DATASET.md`, Report §5, `src/preprocess.py`, `tests/test_data_integrity.py` | ✅ · ▶ preprocess |
| 3 | **Algorithm understanding (20)** – how it works, why chosen, parameters, input/output | `docs/ALGORITHM.md`, Report §6.2–6.3, `results/` tuning table | ✅ · read & understand it |
| 4 | **Model implementation (15)** – full pipeline, correct model, same preprocessing at inference, real predictions | `src/train.py`, `src/predict.py`, tests `test_inference_preprocessing_matches_training`, `test_predictions_are_real_not_hardcoded` | ✅ · ▶ train |
| 5 | **Model evaluation (12)** – metrics, unseen test data, plots, error analysis | `src/evaluate.py` → `results/metrics.csv`, `confusion_matrix_*.png`, `roc_curves.png`, `error_analysis.csv`, `error_summary.json`; Report §9 | ✅ · ▶ evaluate · ✍ "Reading the errors" paragraph |
| 6 | **Streamlit app (20)** – real inference, input UI, result display, validation/error handling, end-to-end flow, **cloud deployment (5)** | `app/streamlit_app.py`, `src/predict.py::validate_input`, `DEPLOYMENT.md` | ✅ app · ▶ deploy it (5 marks!) |
| 7 | **Testing & reliability (12)** – representative inputs, invalid/boundary, evidence, consistency | `tests/` (10 representative + ~20 invalid/boundary + consistency), `results/test_evidence.txt` | ✅ · ▶ `python -m src.run_tests` |
| 8 | **Individual viva (10)** | `docs/VIVA_PREP.md` (trace + Q&A) | each member: practise |
| 9 | **Live modification (10)** | `docs/VIVA_PREP.md` §C cheat-sheet | each member: practise 3–4 edits |
| 10 | **Report, code & presentation (12)** – report, organised code, presentation, complete deliverables | Report (`python -m src.build_report`), clean `src/`, comments | ✅ · ✍ finalise report · **presentation NOT included here** |
| 11 | **Overall demonstration (10)** | app + `VIVA_PREP.md` §D | ▶ rehearse |

## Deduction rules – avoid these
| Deduction | How to avoid |
|---|---|
| Submission guidelines not followed (−2) | ONE zip, ONE member uploads on GCR only (`python -m src.make_submission_zip --group N`) |
| **Missing any mandatory deliverable (−20 %)** | Source code ✅ · Report ✍ · Live demo ✅ · **Presentation slides – still required by the project statement, not in this repo** · Evidence of evaluation ✅ (`results/`) |
| App not working live (−20 %) | rehearse; keep Cloud link open as backup |
| Use case not per statement (−30 %) | genuine problem + real ML model + Streamlit: all satisfied |
| Scope unjustified (−30 %) | Report §2 justifies scope; keep the "screening aid, not fact-checker" framing |
| Each member without a laptop running the project (−20 %) | every member runs `pip install -r requirements.txt` and tests `streamlit run app/streamlit_app.py` **before** demo day |

## Project-statement mandatory items
* Path A ML model ✅ · Streamlit ✅ · algorithm justified against use case ✅ (Report §6.2) · dataset documented ✅
* Metrics reported **and interpreted** ✅ (Report §9) · pipeline diagram ✅ (`results/pipeline_diagram.png`)
* Testing with representative inputs + evidence ✅ · limitations ✅ · single zip on GCR ✅ · every member can explain the code ▶
