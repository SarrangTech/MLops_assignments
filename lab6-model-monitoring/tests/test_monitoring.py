"""End-to-end monitoring behaviour on the real split.

A batch drawn from the reference window itself must come back
STABLE (it is the baseline), and a batch whose features are
deliberately shifted must be flagged. The retraining rule is tested
on synthetic ledgers.
"""

import numpy as np
import pytest

from src.data import labels, load_splits
from src.features import FEATURE_COLUMNS
from src.monitoring import (
    apply_retraining_rule,
    build_reference_profile,
    evaluate_batch,
)
from src.train import build_candidates


@pytest.fixture(scope="module")
def model_and_profile():
    splits = load_splits()
    model = build_candidates()["hist_gradient_boosting"]
    train = splits["fit"]
    model.fit(train[FEATURE_COLUMNS], labels(train))
    profile = build_reference_profile(model, splits["reference"])
    return model, profile, splits


def test_reference_batch_scores_stable(model_and_profile):
    model, profile, splits = model_and_profile
    entry = evaluate_batch(model, profile, splits["reference"], 0)
    assert entry["status"] == "STABLE"
    assert entry["drifted_share"] == 0.0
    assert entry["auc_drop"] == 0.0


def test_shifted_batch_is_flagged(model_and_profile):
    model, profile, splits = model_and_profile
    shifted = splits["reference"].copy()
    rng = np.random.default_rng(0)
    shifted["nswprice"] = shifted["nswprice"] * 3.0
    shifted["nswdemand"] = shifted["nswdemand"] + rng.normal(0.5, 0.1, len(shifted))
    shifted["vicdemand"] = shifted["vicdemand"] * 0.2
    entry = evaluate_batch(model, profile, shifted, 99)
    assert "nswprice" in entry["drifted_features"]
    assert entry["status"] in {"WARNING", "CRITICAL"}


def test_retraining_rule_needs_two_consecutive_criticals():
    ledger = [
        {"batch": 0, "status": "CRITICAL"},
        {"batch": 1, "status": "STABLE"},
        {"batch": 2, "status": "CRITICAL"},
        {"batch": 3, "status": "CRITICAL"},
        {"batch": 4, "status": "STABLE"},
    ]
    apply_retraining_rule(ledger)
    assert not ledger[0]["retraining_recommended"]
    assert not ledger[2]["retraining_recommended"]
    assert ledger[3]["retraining_recommended"]
    assert ledger[3]["retraining_first_recommended_at_batch"] == 3
    assert ledger[4]["retraining_recommended"]  # latched


def test_profile_is_json_serialisable(model_and_profile):
    import json

    _, profile, _ = model_and_profile
    json.dumps(profile)  # must not raise
    assert profile["reference_metrics"]["roc_auc"] > 0.5
