"""Load the modeling sample and split it into train / validation / test."""

from pathlib import Path

import pandas as pd

from .preprocess import build_text

REQUIRED_COLUMNS = {"review_id", "product_category", "label", "split", "review_body"}
SPLITS = ("train", "validation", "test")


def validate(df: pd.DataFrame) -> None:
    """Basic data validation: schema, label values, split values, no missing labels."""
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df["label"].isna().any():
        raise ValueError("Missing labels found")
    bad_labels = set(df["label"].unique()) - {0, 1, 2}
    if bad_labels:
        raise ValueError(f"Invalid labels: {bad_labels}")
    bad_splits = set(df["split"].unique()) - set(SPLITS)
    if bad_splits:
        raise ValueError(f"Invalid split values: {bad_splits}")


def load_sample(cfg: dict) -> pd.DataFrame:
    """Read the Parquet sample folder, validate it and add a cleaned `text` column."""
    path = Path(cfg["data"]["sample_path"])
    df = pd.read_parquet(path)
    df["label"] = df["label"].astype(int)
    validate(df)
    df["text"] = build_text(df, cfg["data"]["text_columns"])
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df


def get_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return a dict {split_name: DataFrame}."""
    return {s: df[df["split"] == s].reset_index(drop=True) for s in SPLITS}
