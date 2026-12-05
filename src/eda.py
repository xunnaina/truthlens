"""
Exploratory data analysis on the RAW WELFake file.
Prints a label sanity check and saves figures to results/eda/.

Run:  python -m src.eda
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.data_loader import load_raw, to_internal_label
from src.preprocess import combine_title_text, clean_text, label_direction_check, n_words


def main():
    config.EDA_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    print(f"Rows in file: {len(df):,}")
    print("\nMissing values:\n", df.isna().sum().to_string())

    df = df.dropna(subset=["label_raw"])
    df = df[df["label_raw"].isin([0, 1])].copy()
    df["label"] = to_internal_label(df["label_raw"])
    df["clean"] = [clean_text(combine_title_text(a, b)) for a, b in zip(df["title"], df["text"])]
    df["n_words"] = df["clean"].map(n_words)

    # ---- label direction sanity check (IMPORTANT: confirm before training)
    chk = label_direction_check(df)
    print("\n=== LABEL CHECK ===")
    print(f"'Reuters' appears in {chk['reuters_share_label0']:.1%} of raw label 0 "
          f"and {chk['reuters_share_label1']:.1%} of raw label 1.")
    print("Reuters publishes genuine news, so the label with MORE Reuters mentions is REAL.")
    print("Data suggests raw label 1 is:", "REAL" if chk["data_suggests_label1_is_real"] else "FAKE")
    print("config.RAW_LABEL_1_IS_REAL =", config.RAW_LABEL_1_IS_REAL,
          "->", "OK" if chk["consistent"] else "MISMATCH - flip it in src/config.py")

    for lab, name in [(0, "GENUINE"), (1, "MISLEADING")]:
        print(f"\n--- 3 random {name} samples (internal label {lab}) ---")
        for _, r in df[df["label"] == lab].sample(3, random_state=1).iterrows():
            print("  *", str(r["title"])[:110])

    # ---- figures
    counts = df["label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.bar(["Genuine", "Misleading"], [counts.get(0, 0), counts.get(1, 0)], color=["#2a9d8f", "#e76f51"])
    ax.set_title("Class distribution (raw)")
    ax.set_ylabel("Articles")
    fig.tight_layout(); fig.savefig(config.EDA_DIR / "class_distribution.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    cap = df["n_words"].quantile(0.99)
    for lab, name, col in [(0, "Genuine", "#2a9d8f"), (1, "Misleading", "#e76f51")]:
        ax.hist(df.loc[df["label"] == lab, "n_words"].clip(upper=cap), bins=50, alpha=0.6, label=name, color=col)
    ax.set_title("Article length (words, capped at 99th pct)")
    ax.set_xlabel("Words"); ax.set_ylabel("Articles"); ax.legend()
    fig.tight_layout(); fig.savefig(config.EDA_DIR / "length_distribution.png", dpi=150); plt.close(fig)

    miss = load_raw().isna().sum()
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.bar(miss.index, miss.values, color="#577590")
    ax.set_title("Missing values per column (raw)")
    fig.tight_layout(); fig.savefig(config.EDA_DIR / "missing_values.png", dpi=150); plt.close(fig)

    dup = int(df.duplicated(subset="clean").sum())
    print(f"\nDuplicate cleaned texts: {dup:,}")
    print(f"Figures saved to {config.EDA_DIR}")


if __name__ == "__main__":
    main()
