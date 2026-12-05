"""Loading the raw WELFake CSV and mapping its labels to the internal coding."""
import pandas as pd

from src import config


def load_raw(path=config.RAW_CSV) -> pd.DataFrame:
    """Read WELFake and return a frame with columns: title, text, label_raw."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download WELFake_Dataset.csv (https://zenodo.org/record/4561253) "
            "and place it in data/raw/."
        )
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = {"title", "text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"Raw CSV is missing columns: {sorted(missing)}")
    df = df[["title", "text", "label"]].rename(columns={"label": "label_raw"})
    df["label_raw"] = pd.to_numeric(df["label_raw"], errors="coerce")
    return df


def to_internal_label(label_raw: pd.Series) -> pd.Series:
    """Map raw labels to the internal coding (1 = misleading/fake, 0 = genuine)."""
    if config.RAW_LABEL_1_IS_REAL:
        return (label_raw == 0).astype(int)
    return (label_raw == 1).astype(int)
