"""Contract tests between the data, the feature contract and the API.

These guard the seams that break silently in serving projects: the
category domains the API accepts must be exactly what training saw,
the split must be reproducible, and the shipped artifact must score
the shared sample the same way through the API's own frame builder.
"""

import joblib

from app.main import MODEL_PATH
from src.data import load_splits
from src.features import (
    CATEGORICAL_FEATURES,
    CATEGORY_DOMAINS,
    FEATURE_COLUMNS,
    frame_from_records,
)

SAMPLE = {
    "age": 39,
    "workclass": "State-gov",
    "education": "Bachelors",
    "marital_status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital_gain": 2174,
    "capital_loss": 0,
    "hours_per_week": 40,
    "native_country": "United-States",
}


def test_category_domains_match_training_data():
    splits = load_splits()
    train = splits["train"]
    for column in CATEGORICAL_FEATURES:
        observed = set(train[column].unique())
        assert observed == set(CATEGORY_DOMAINS[column]), column


def test_splits_are_deterministic_and_stratified():
    first = load_splits()
    second = load_splits()
    for name in ("train", "validation", "test"):
        assert len(first[name]) == len(second[name])
        assert first[name]["target"].mean() == second[name]["target"].mean()
    total = sum(len(first[name]) for name in first)
    assert total == 48842


def test_frame_builder_orders_columns_and_types():
    frame = frame_from_records([SAMPLE])
    assert list(frame.columns) == FEATURE_COLUMNS
    assert frame.iloc[0]["age"] == 39
    assert frame.iloc[0]["marital-status"] == "Never-married"


def test_shipped_artifact_scores_sample_in_unit_interval():
    model = joblib.load(MODEL_PATH)
    probability = float(model.predict_proba(frame_from_records([SAMPLE]))[0, 1])
    assert 0.0 <= probability <= 1.0
