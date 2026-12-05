"""Draw the system pipeline diagram used in the report -> results/pipeline_diagram.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src import config


def _box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=color, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, wrap=True)


def _arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#333"))


def main():
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6); ax.axis("off")
    blue, green, orange, grey = "#cfe8ff", "#d4f1d4", "#ffe3c2", "#eeeeee"

    ax.text(0.1, 5.65, "TRAINING PIPELINE (offline)", fontsize=11, weight="bold")
    top = [
        ("WELFake dataset\n72,134 labelled news\narticles (title + text)", grey),
        ("Cleaning\nURL / HTML / source-tag\nremoval, lowercase,\ndrop short rows", blue),
        ("Leakage control\nremove duplicates and\nconflicting labels", blue),
        ("Stratified split\n70 % train\n15 % validation\n15 % test", blue),
        ("TF-IDF features\n(1-2 grams, 50k terms)\nfitted on TRAIN only", green),
        ("Train + tune\nLogistic Regression (primary)\nLinear SVM, Naive Bayes\n(tuned on validation)", green),
    ]
    xs = [0.1, 2.2, 4.3, 6.4, 8.5, 10.6]
    for x, (t, c) in zip(xs, top):
        _box(ax, x, 3.9, 1.9, 1.4, t, c)
    for a, b in zip(xs[:-1], xs[1:]):
        _arrow(ax, a + 1.9, 4.6, b, 4.6)

    _box(ax, 10.6, 2.0, 1.9, 1.4,
         "Evaluation on unseen test set\nAcc / Prec / Rec / F1 / AUC\nconfusion matrix\nerror analysis", orange)
    _arrow(ax, 11.55, 3.9, 11.55, 3.4)
    _box(ax, 8.5, 2.0, 1.9, 1.4, "Saved model\nmodels/pipeline_lr.joblib\n(TF-IDF + classifier)", grey)
    _arrow(ax, 10.6, 2.7, 10.4, 2.7)

    ax.text(0.1, 1.55, "INFERENCE PIPELINE (Streamlit app, live)", fontsize=11, weight="bold")
    bottom = [
        ("User pastes a\nheadline or article", grey),
        ("Input validation\nempty / too short /\nnon-English / too long", orange),
        ("Same clean_text()\nas in training", blue),
        ("Saved TF-IDF +\nLogistic Regression\npredict_proba", green),
        ("Result shown\nverdict + confidence +\nkey terms + warnings", orange),
    ]
    xs2 = [0.1, 2.7, 5.3, 7.9, 10.5]
    for x, (t, c) in zip(xs2, bottom):
        _box(ax, x, 0.15, 2.0, 1.15, t, c)
    for a, b in zip(xs2[:-1], xs2[1:]):
        _arrow(ax, a + 2.0, 0.72, b, 0.72)
    _arrow(ax, 9.45, 2.0, 8.9, 1.3)  # saved model -> inference model

    fig.tight_layout()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / "pipeline_diagram.png"
    fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    main()
