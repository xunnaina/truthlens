"""
Evaluate every trained model on the UNSEEN test split.

Outputs (in results/):
  metrics.csv / metrics.json       accuracy, precision, recall, F1, ROC-AUC (+ train accuracy)
  confusion_matrix_<model>.png     one per model
  roc_curves.png, model_comparison.png
  top_features.csv / top_features.png   most influential terms of the primary model
  error_analysis.csv               every misclassified test article (primary model)
  error_summary.json               FP / FN counts, error rate by article length
  accuracy_by_length.csv / .png

Run:  python -m src.evaluate
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from src import config

CLASS_LABELS = ["Genuine", "Misleading"]


def _scores(pipe, texts):
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(texts)[:, 1]
    return pipe.decision_function(texts)


def _plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASS_LABELS); ax.set_yticks([0, 1], CLASS_LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title, fontsize=10)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    if not config.TEST_CSV.exists():
        raise FileNotFoundError("Run `python -m src.preprocess` and `python -m src.train` first.")
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(config.TEST_CSV).dropna(subset=["text_clean"])
    train = pd.read_csv(config.TRAIN_CSV).dropna(subset=["text_clean"])
    y_test = test["label"].values
    print(f"Evaluating on {len(test):,} unseen test articles")

    rows, roc_data, pipes = [], {}, {}
    for key, path in config.MODEL_FILES.items():
        if not path.exists():
            print(f"  (skipping {key}: {path.name} not found)")
            continue
        pipe = joblib.load(path)
        pipes[key] = pipe
        pred = pipe.predict(test["text_clean"])
        score = _scores(pipe, test["text_clean"])
        # train accuracy on a sample, to check for over-fitting
        samp = train.sample(min(10_000, len(train)), random_state=config.RANDOM_SEED)
        train_acc = accuracy_score(samp["label"], pipe.predict(samp["text_clean"]))
        row = {
            "model": key, "name": config.MODEL_DISPLAY[key],
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, score),
            "train_accuracy": train_acc,
        }
        rows.append(row)
        roc_data[key] = roc_curve(y_test, score)
        _plot_cm(confusion_matrix(y_test, pred), config.MODEL_DISPLAY[key],
                 config.RESULTS_DIR / f"confusion_matrix_{key}.png")
        print(f"  {key:4s} acc={row['accuracy']:.4f} P={row['precision']:.4f} "
              f"R={row['recall']:.4f} F1={row['f1']:.4f} AUC={row['roc_auc']:.4f}")

    metrics = pd.DataFrame(rows).round(4)
    metrics.to_csv(config.RESULTS_DIR / "metrics.csv", index=False)
    (config.RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics.to_dict("records"), indent=2))

    # ---- ROC curves + comparison bars
    fig, ax = plt.subplots(figsize=(5, 4))
    for key, (fpr, tpr, _) in roc_data.items():
        ax.plot(fpr, tpr, label=key.upper())
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)"); ax.legend()
    fig.tight_layout(); fig.savefig(config.RESULTS_DIR / "roc_curves.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(metrics)); w = 0.2
    for i, m in enumerate(["accuracy", "precision", "recall", "f1"]):
        ax.bar(x + i * w, metrics[m], w, label=m)
    ax.set_xticks(x + 1.5 * w, [k.upper() for k in metrics["model"]])
    ax.set_ylim(max(0, metrics[["accuracy", "precision", "recall", "f1"]].min().min() - 0.05), 1.0)
    ax.set_title("Model comparison (test set)"); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(config.RESULTS_DIR / "model_comparison.png", dpi=150); plt.close(fig)

    # ---- primary model: top features + error analysis
    primary = pipes.get(config.PRIMARY_MODEL)
    if primary is None:
        print("Primary model missing - skipping error analysis")
        return
    vec, clf = primary.named_steps["tfidf"], primary.named_steps["clf"]
    names = vec.get_feature_names_out()
    coef = clf.coef_[0]
    order = np.argsort(coef)
    top = pd.concat([
        pd.DataFrame({"term": names[order[::-1][:20]], "weight": coef[order[::-1][:20]], "pushes_towards": "misleading"}),
        pd.DataFrame({"term": names[order[:20]], "weight": coef[order[:20]], "pushes_towards": "genuine"}),
    ])
    top.round(4).to_csv(config.RESULTS_DIR / "top_features.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, part, col, ttl in [(axes[0], top[top.pushes_towards == "misleading"], "#e76f51", "Terms -> Misleading"),
                               (axes[1], top[top.pushes_towards == "genuine"], "#2a9d8f", "Terms -> Genuine")]:
        ax.barh(part["term"][::-1], part["weight"].abs()[::-1], color=col)
        ax.set_title(ttl, fontsize=10); ax.tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(config.RESULTS_DIR / "top_features.png", dpi=150); plt.close(fig)

    p = primary.predict_proba(test["text_clean"])[:, 1]
    pred = (p >= 0.5).astype(int)
    test = test.assign(pred=pred, p_misleading=p, correct=(pred == y_test))
    err = test[~test["correct"]].copy()
    err["error_type"] = np.where(err["label"] == 0, "false positive (genuine flagged misleading)",
                                 "false negative (misleading passed as genuine)")
    err["confidence"] = np.maximum(err["p_misleading"], 1 - err["p_misleading"])
    err["snippet"] = err["text_clean"].str.slice(0, 200)
    err = err.sort_values("confidence", ascending=False)
    err[["title", "error_type", "label", "pred", "p_misleading", "confidence", "n_words", "snippet"]] \
        .round(4).to_csv(config.RESULTS_DIR / "error_analysis.csv", index=False)

    bins = [0, 50, 200, 500, 1_000_000]
    names_b = ["<50 words", "50-200", "200-500", ">500"]
    test["length_bucket"] = pd.cut(test["n_words"], bins=bins, labels=names_b, right=False)
    by_len = (test.groupby("length_bucket", observed=True)
              .agg(articles=("correct", "size"), accuracy=("correct", "mean")).round(4).reset_index())
    by_len.to_csv(config.RESULTS_DIR / "accuracy_by_length.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 3.3))
    ax.bar(by_len["length_bucket"].astype(str), by_len["accuracy"], color="#577590")
    ax.set_ylim(max(0, by_len["accuracy"].min() - 0.05), 1.0)
    ax.set_title("Accuracy by article length (primary model)", fontsize=10)
    fig.tight_layout(); fig.savefig(config.RESULTS_DIR / "accuracy_by_length.png", dpi=150); plt.close(fig)

    fp = int((err["label"] == 0).sum()); fn = int((err["label"] == 1).sum())
    summary = {
        "test_size": int(len(test)), "errors": int(len(err)),
        "error_rate": round(len(err) / len(test), 4),
        "false_positives": fp, "false_negatives": fn,
        "mean_words_errors": round(float(err["n_words"].mean()), 1) if len(err) else None,
        "mean_words_all": round(float(test["n_words"].mean()), 1),
        "mean_confidence_on_errors": round(float(err["confidence"].mean()), 4) if len(err) else None,
        "errors_with_confidence_above_0.9": int((err["confidence"] > 0.9).sum()),
        "accuracy_by_length": by_len.to_dict("records"),
    }
    (config.RESULTS_DIR / "error_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nError analysis:", json.dumps({k: v for k, v in summary.items() if k != "accuracy_by_length"}, indent=2))
    print(f"\nAll outputs saved in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
