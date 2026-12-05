# Deploy on Streamlit Community Cloud (5 marks)

The rubric awards marks for deployment on **Streamlit Community Cloud**. Do this once the model is trained.

## 1. Train with the pinned versions
`requirements.txt` pins `scikit-learn==1.6.1`. Train in an environment created from it, otherwise the `.joblib` may
not load on the cloud (pickles are version-sensitive).
```bash
pip install -r requirements.txt
python -m src.run_pipeline
```

## 2. Check the files that MUST be in the repo
| File | Why |
|---|---|
| `app/streamlit_app.py` | entry point |
| `requirements.txt` (repo root) | cloud installs from it |
| `src/` | imported by the app |
| `models/pipeline_lr.joblib` + `models/model_card.json` | the model the app loads (a few MB, well under GitHub's 100 MB limit) |
| `results/*.png`, `results/metrics.csv` | shown in the "Model performance" tab |

`data/raw` and `data/processed` are git-ignored on purpose. Check the model size: `dir models` (should be far below 100 MB).

## 3. Push to GitHub
```bash
git init
git add .
git commit -m "TruthLens"
git branch -M main
git remote add origin https://github.com/<you>/truthlens.git
git push -u origin main
```
(Create the empty repo on github.com first. A public repo is simplest.)

## 4. Deploy
1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** → pick the repo, branch `main`, main file path **`app/streamlit_app.py`**.
3. Advanced settings → choose Python 3.11 or 3.12.
4. Deploy. First build takes a few minutes.
5. Copy the `https://<name>.streamlit.app` URL into the report, README and the project sheet.

## 5. Verify
* The app opens without an error banner; "Analyze" works with a sample.
* Empty input shows a friendly warning, not a stack trace.
* "Model performance" tab shows the metrics table and images.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `Trained model not found` | `models/pipeline_lr.joblib` wasn't committed (check `.gitignore`, `git add -f models/pipeline_lr.joblib`) |
| `ModuleNotFoundError: joblib` | Confirm Streamlit is deploying the latest `main` branch with the root `requirements.txt`, then use **Manage app → Reboot** to rebuild dependencies |
| `InconsistentVersionWarning` / unpickle error | retrain with the pinned sklearn version and push the new model |
| `ModuleNotFoundError: src` | main file path must be `app/streamlit_app.py` from the repo root |
| Build fails on a package | remove the version pin of that package, keep `scikit-learn==1.6.1` |
| App sleeps after inactivity | normal on the free tier; open the link before the demo to wake it |
