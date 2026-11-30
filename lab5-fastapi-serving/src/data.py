"""Dataset loading, cleaning and splitting for the Adult income task.

The dataset is pinned as a snapshot at data/adult.csv (taken from
OpenML 'adult' version 2 on 2026-11-27; sha256 recorded in the model
card at training time), so training runs are reproducible and need
no network. If the snapshot file is missing, load_raw falls back to
downloading from OpenML.

The split is stratified and seeded so every run of the training
pipeline, local or in CI, works on identical rows: 70% train,
15% validation (used for model selection), 15% test (scored once,
after selection).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    POSITIVE_LABEL,
    TARGET_COLUMN,
)

RANDOM_SEED = 42
MISSING_CATEGORY = "Unknown"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "adult.csv"


def load_raw() -> pd.DataFrame:
    """Read the pinned snapshot, or download from OpenML if absent."""
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    dataset = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    return dataset.frame.copy()


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the modelling frame: features plus a binary target.

    - 'fnlwgt' and 'education-num' are dropped (survey weight, and a
      duplicate encoding of 'education').
    - Missing categorical values (NaN, written '?' in the raw file)
      become the explicit category 'Unknown' so the served model sees
      the same value the API accepts.
    - The target becomes 1 for '>50K' and 0 otherwise.
    """
    cleaned = frame.copy()
    for column in CATEGORICAL_FEATURES:
        cleaned[column] = cleaned[column].astype(object)
        cleaned[column] = cleaned[column].where(
            cleaned[column].notna(), MISSING_CATEGORY
        )
        cleaned[column] = cleaned[column].astype(str)
    cleaned["target"] = (cleaned[TARGET_COLUMN] == POSITIVE_LABEL).astype(int)
    return cleaned[FEATURE_COLUMNS + ["target"]]


def load_splits() -> dict[str, pd.DataFrame]:
    """Cleaned train / validation / test frames with a fixed seed."""
    cleaned = clean(load_raw())
    train, rest = train_test_split(
        cleaned,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=cleaned["target"],
    )
    validation, test = train_test_split(
        rest,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=rest["target"],
    )
    return {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def describe_splits(splits: dict[str, pd.DataFrame]) -> dict:
    """Row counts and positive rates per split, for the model card."""
    return {
        name: {
            "rows": len(frame),
            "positive_rate": float(np.round(frame["target"].mean(), 4)),
        }
        for name, frame in splits.items()
    }
