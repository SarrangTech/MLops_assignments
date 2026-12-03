"""Dataset loading and the chronological split for the monitoring replay.

The dataset ships as a pinned snapshot at data/electricity.csv
(taken from OpenML 'electricity' version 1 on 2026-12-03; sha256
recorded in the model card at training time), so every run works on
identical rows with no network. If the snapshot is missing,
load_raw falls back to downloading from OpenML.

The split is chronological, never shuffled: a monitoring system is
judged on data that arrives after the model was trained, in order.
The source file's rounded 'date' column has small local
disorderings, so load_raw applies a stable sort on 'date' first:
records that share a timestamp keep their original relative order,
and the time axis the replay runs on is monotonic.

  fit         first 32%   model fitting
  validation  next 8%     model selection (still inside the
                          training period)
  reference   next 10%    the monitoring baseline: feature
                          distributions and performance the
                          production stream is compared against
  production  last 50%    replayed in time order as monitoring
                          batches, as if arriving live
"""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

from src.features import CATEGORICAL_FEATURES, TARGET_COLUMN

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "electricity.csv"

FIT_FRACTION = 0.32
VALIDATION_END_FRACTION = 0.40
REFERENCE_END_FRACTION = 0.50
BATCH_SIZE = 1512  # 31.5 days of half-hour records per batch


def load_raw() -> pd.DataFrame:
    """Read the pinned snapshot, or download from OpenML if absent."""
    if DATA_PATH.exists():
        frame = pd.read_csv(DATA_PATH, dtype={"day": str})
    else:
        dataset = fetch_openml(
            "electricity", version=1, as_frame=True, parser="auto"
        )
        frame = dataset.frame.copy()
        frame["day"] = frame["day"].astype(str)
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype(str)
    frame = frame.sort_values("date", kind="mergesort").reset_index(drop=True)
    return frame


def load_splits() -> dict[str, pd.DataFrame]:
    """Chronological fit / validation / reference / production split."""
    frame = load_raw()
    n_rows = len(frame)
    fit_end = int(n_rows * FIT_FRACTION)
    validation_end = int(n_rows * VALIDATION_END_FRACTION)
    reference_end = int(n_rows * REFERENCE_END_FRACTION)
    return {
        "fit": frame.iloc[:fit_end].reset_index(drop=True),
        "validation": frame.iloc[fit_end:validation_end].reset_index(drop=True),
        "reference": frame.iloc[validation_end:reference_end].reset_index(
            drop=True
        ),
        "production": frame.iloc[reference_end:].reset_index(drop=True),
    }


def production_batches(production: pd.DataFrame) -> list[pd.DataFrame]:
    """Slice the production window into time-ordered monitoring batches."""
    batches = [
        production.iloc[start : start + BATCH_SIZE].reset_index(drop=True)
        for start in range(0, len(production), BATCH_SIZE)
    ]
    return [batch for batch in batches if len(batch) >= 500]


def labels(frame: pd.DataFrame) -> pd.Series:
    """Binary target: 1 for UP, 0 for DOWN."""
    from src.features import POSITIVE_LABEL

    return (frame[TARGET_COLUMN] == POSITIVE_LABEL).astype(int)


def describe_splits(splits: dict[str, pd.DataFrame]) -> dict:
    """Row counts and positive rates per split, for the model card."""
    return {
        name: {
            "rows": int(len(frame)),
            "positive_rate": round(float(labels(frame).mean()), 4),
        }
        for name, frame in splits.items()
    }
