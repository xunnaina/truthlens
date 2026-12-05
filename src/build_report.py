"""
Fill report/REPORT_TEMPLATE.md with the real numbers from results/ and write
report/TruthLens_Report.md.  Convert that file to Word/PDF afterwards
(see README, section "Report").

Run:  python -m src.build_report
"""
import json
import re

import pandas as pd

from src import config

TEMPLATE = config.REPORT_DIR / "REPORT_TEMPLATE.md"
OUTPUT = config.REPORT_DIR / "TruthLens_Report.md"


def _read_json(p):
    return json.loads(p.read_text()) if p.exists() else None


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    text = TEMPLATE.read_text()
    fills = {}
    missing = "*[run the pipeline to fill this section]*"

    stats = _read_json(config.DATASET_STATS_JSON)
    if stats:
        cc, ss = stats["class_counts"], stats["split_sizes"]
        rows = [
            ("Rows in raw CSV", f"{stats['raw_rows']:,}"),
            ("Rows with missing label (dropped)", f"{stats['null_label']:,}"),
            ("Rows with missing title / text", f"{stats['null_title']:,} / {stats['null_text']:,}"),
            (f"Dropped: fewer than {config.MIN_WORDS} words after cleaning", f"{stats['dropped_too_short']:,}"),
            ("Dropped: same text with conflicting labels", f"{stats['dropped_conflicting_duplicates']:,}"),
            ("Dropped: exact duplicate texts", f"{stats['dropped_exact_duplicates']:,}"),
            ("**Final usable articles**", f"**{stats['clean_rows']:,}**"),
            ("Genuine / Misleading", f"{cc['genuine(0)']:,} / {cc['misleading(1)']:,}"),
            ("Train / Validation / Test", f"{ss['train']:,} / {ss['val']:,} / {ss['test']:,}"),
            ("Mean / median words per article", f"{stats['words_mean']:.0f} / {stats['words_median']:.0f}"),
        ]
        fills["DATASET_STATS_TABLE"] = _md_table(pd.DataFrame(rows, columns=["Item", "Value"]))
        fills["N_FINAL"] = f"{stats['clean_rows']:,}"
        fills["N_TRAIN"], fills["N_VAL"], fills["N_TEST"] = (f"{ss[k]:,}" for k in ("train", "val", "test"))

    card = _read_json(config.MODEL_CARD_JSON)
    if card:
        rows = []
        for k, m in card["models"].items():
            grid = ", ".join(f"{g[m['tuned_param']]}→{g['val_f1']:.4f}" for g in m["tuning_log"])
            rows.append((m["name"], m["tuned_param"], m["best_value"], f"{m['best_val_f1']:.4f}", grid))
        fills["TUNING_TABLE"] = _md_table(pd.DataFrame(
            rows, columns=["Model", "Tuned parameter", "Best value", "Best validation F1", "All tried (value→val F1)"]))
        fills["VOCAB_SIZE"] = f"{card['vocab_size']:,}"
        fills["SKLEARN"] = card["sklearn"]
        fills["BEST_C"] = str(card["models"]["lr"]["best_value"])

    mpath = config.RESULTS_DIR / "metrics.csv"
    if mpath.exists():
        m = pd.read_csv(mpath)
        view = m[["name", "accuracy", "precision", "recall", "f1", "roc_auc", "train_accuracy"]].copy()
        view.columns = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Train acc."]
        fills["METRICS_TABLE"] = _md_table(view)
        best = m.sort_values("f1", ascending=False).iloc[0]
        prim = m[m["model"] == config.PRIMARY_MODEL].iloc[0]
        fills["PRIMARY_ACC"] = f"{prim['accuracy']:.2%}"
        fills["PRIMARY_F1"] = f"{prim['f1']:.4f}"
        fills["PRIMARY_GAP"] = f"{(prim['train_accuracy'] - prim['accuracy']) * 100:.1f}"
        short = lambda n: n.replace(" (primary)", "")
        if best["model"] == config.PRIMARY_MODEL:
            lead = f"The primary model, {short(prim['name'])}, also achieved the highest test F1 of the three models."
        else:
            lead = (f"The highest test F1 was obtained by **{short(best['name'])}** (F1 = {best['f1']:.4f}); "
                    f"the primary model, {short(prim['name'])}, was kept for its probability output and explainability.")
        fills["BEST_MODEL_SENTENCE"] = (
            f"{lead} Primary-model test results: accuracy {prim['accuracy']:.2%}, precision "
            f"{prim['precision']:.4f}, recall {prim['recall']:.4f}, F1 {prim['f1']:.4f}, ROC-AUC {prim['roc_auc']:.4f}."
        )

    es = _read_json(config.RESULTS_DIR / "error_summary.json")
    if es:
        fills["ERROR_SUMMARY"] = (
            f"The primary model misclassified **{es['errors']:,}** of {es['test_size']:,} test articles "
            f"(error rate {es['error_rate']:.2%}): **{es['false_positives']:,} false positives** (genuine articles "
            f"flagged as misleading) and **{es['false_negatives']:,} false negatives** (misleading articles passed "
            f"as genuine). Misclassified articles had a mean length of {es['mean_words_errors']} words versus "
            f"{es['mean_words_all']} for all test articles. The mean confidence on errors was "
            f"{es['mean_confidence_on_errors']}, and {es['errors_with_confidence_above_0.9']:,} errors were made with "
            f"confidence above 0.9. The full list is in `results/error_analysis.csv`."
        )
        lt = pd.DataFrame(es["accuracy_by_length"])
        lt.columns = ["Article length", "Test articles", "Accuracy"]
        fills["LENGTH_TABLE"] = _md_table(lt)

    tf = config.RESULTS_DIR / "top_features.csv"
    if tf.exists():
        t = pd.read_csv(tf)
        mis = ", ".join(t[t.pushes_towards == "misleading"]["term"].head(10))
        gen = ", ".join(t[t.pushes_towards == "genuine"]["term"].head(10))
        fills["TOP_TERMS"] = (f"Strongest terms pushing towards **misleading**: {mis}.  \n"
                              f"Strongest terms pushing towards **genuine**: {gen}.")

    ev = config.RESULTS_DIR / "test_evidence.txt"
    if ev.exists():
        body = ev.read_text()
        passed = len(re.findall(r" PASSED", body))
        failed = len(re.findall(r" FAILED", body))
        skipped = len(re.findall(r" SKIPPED", body))
        fills["TEST_SUMMARY"] = (f"The automated suite (`python -m src.run_tests`) reported **{passed} passed, "
                                 f"{failed} failed, {skipped} skipped**. Full output: `results/test_evidence.txt`.")

    for key, val in fills.items():
        text = text.replace("{{" + key + "}}", val)
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: missing, text)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text)
    left = len(re.findall(r"\[\[.*?\]\]", text))
    print(f"Report written to {OUTPUT}")
    print(f"{left} manual placeholder(s) [[...]] still to fill by hand (names, roll numbers, etc.).")


if __name__ == "__main__":
    main()
