"""
TruthLens - Streamlit app.

Flow: user input -> validation -> same cleaning as training -> saved
TF-IDF + Logistic Regression model -> verdict, confidence, key terms.

Run locally:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

# make `src` importable both locally and on Streamlit Community Cloud
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import config
from src.predict import InvalidInputError, load_model, predict

st.set_page_config(page_title="TruthLens - Fake News Detection", page_icon="🔍", layout="centered")

SAMPLES = {
    "Wire-service style report": (
        "The central bank left its benchmark interest rate unchanged on Wednesday, saying inflation "
        "had eased over the past quarter while employment remained steady. Officials said any future "
        "move would depend on incoming economic data, according to a statement released after the "
        "two-day policy meeting."
    ),
    "Sensational style post": (
        "SHOCKING!!! Secret documents PROVE the elites have been hiding the truth from you for years. "
        "The mainstream media will NEVER tell you this - share this before they delete it and wake up, "
        "people! They are lying to all of us and nobody is talking about it."
    ),
    "Short headline": "Parliament passes new budget after lengthy debate",
}


if "input_text" not in st.session_state:
    st.session_state["input_text"] = ""


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return load_model(config.PRIMARY_MODEL)


def _set_sample(name):
    st.session_state["input_text"] = SAMPLES[name]


def _clear():
    st.session_state["input_text"] = ""


def _show_terms(title, terms, colour):
    st.markdown(f"**{title}**")
    if not terms:
        st.caption("none found")
        return
    df = pd.DataFrame(terms, columns=["term", "influence"])
    df["influence"] = df["influence"].abs().round(3)
    st.dataframe(df, hide_index=True, width="stretch")


tab_analyze, tab_perf, tab_about = st.tabs(["🔍 Analyze", "📊 Model performance", "ℹ️ About & limits"])

# ------------------------------------------------------------------ analyze
with tab_analyze:
    st.title("TruthLens")
    st.caption("Fake-news screening: paste a news headline or article and see whether its language "
               "looks misleading or genuine.")

    try:
        get_model()
        model_ok = True
    except FileNotFoundError as e:
        model_ok = False
        st.error(str(e))

    st.markdown("**Try a sample:**")
    cols = st.columns(len(SAMPLES) + 1)
    for col, name in zip(cols, SAMPLES):
        col.button(name, on_click=_set_sample, args=(name,), width="stretch")
    cols[-1].button("Clear", on_click=_clear, width="stretch")

    st.text_area(
        "News headline or article (English)",
        key="input_text", height=220,
        placeholder="Paste a headline or the full article text here...",
        max_chars=config.MAX_INPUT_CHARS,
    )
    st.caption(f"{len(st.session_state.get('input_text', '')):,} / {config.MAX_INPUT_CHARS:,} characters")
    run = st.button("Analyze", type="primary", disabled=not model_ok)

    if run:
        try:
            with st.spinner("Analysing..."):
                result = predict(st.session_state.get("input_text", ""))
        except InvalidInputError as e:
            st.warning(str(e))
        except Exception:
            st.error("The model could not analyse this text. "
                     "Check that the trained model files are available, then try again.")
        else:
            st.divider()
            icon = {"Likely Misleading": "🚩", "Likely Genuine": "✅", "Uncertain": "❓"}[result.verdict]
            st.subheader(f"{icon} {result.verdict}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Confidence", f"{result.confidence:.0%}")
            m2.metric("Probability misleading", f"{result.p_misleading:.0%}")
            m3.metric("Words analysed", result.n_words)
            st.progress(result.p_misleading, text="Probability the text is misleading")

            for w in result.warnings:
                st.info(w)
            if result.verdict == "Uncertain":
                st.info("The model is not confident either way. Verify this story with trusted sources.")

            st.markdown("#### Why? Key terms in this text")
            c1, c2 = st.columns(2)
            with c1:
                _show_terms("Pushing towards MISLEADING", result.misleading_terms, "red")
            with c2:
                _show_terms("Pushing towards GENUINE", result.genuine_terms, "green")

            st.caption("TruthLens judges writing patterns learned from labelled news. It does not check "
                       "facts. Always verify important claims with a reliable source.")

# --------------------------------------------------------------- performance
with tab_perf:
    st.header("Model performance (unseen test set)")
    mpath = config.RESULTS_DIR / "metrics.csv"
    if mpath.exists():
        m = pd.read_csv(mpath).drop(columns=["model"], errors="ignore")
        st.dataframe(m, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        for col, f in [(c1, "confusion_matrix_lr.png"), (c2, "roc_curves.png")]:
            if (config.RESULTS_DIR / f).exists():
                col.image(str(config.RESULTS_DIR / f), width="stretch")
        for f in ["model_comparison.png", "top_features.png", "accuracy_by_length.png"]:
            if (config.RESULTS_DIR / f).exists():
                st.image(str(config.RESULTS_DIR / f), width="stretch")
    else:
        st.info("Run `python -m src.evaluate` to generate the evaluation results.")
    if config.MODEL_CARD_JSON.exists():
        with st.expander("Model card (parameters used for training)"):
            st.json(json.loads(config.MODEL_CARD_JSON.read_text()))

# --------------------------------------------------------------------- about
with tab_about:
    st.header("About TruthLens")
    st.markdown(
        """
**Problem.** Readers meet far more headlines and forwarded stories than they can fact-check.
TruthLens gives a fast first screen so that suspicious content can be checked manually first.

**Model.** TF-IDF features (1-2 word sequences, 50,000 terms) fed to a Logistic Regression classifier,
trained on the WELFake dataset (about 72,000 labelled English news articles).

**Limitations**
- It detects *language patterns* typical of unreliable sources. It does **not** verify facts.
- Trained on English news (mostly US politics from the mid/late 2010s); other topics, languages
  and newer events may be handled less reliably.
- Very short inputs (headlines only) are less reliable than full articles.
- Satire, opinion pieces and breaking news can be mis-classified.
- Use the result as a prompt to verify, never as proof.
        """
    )
