"""The chronological split and batching must never shuffle time."""

from src.data import BATCH_SIZE, load_raw, load_splits, production_batches
from src.features import TIME_COLUMN


def test_snapshot_loads_with_expected_shape():
    frame = load_raw()
    assert len(frame) == 45312
    assert set(frame["class"].unique()) == {"UP", "DOWN"}


def test_splits_are_chronological_and_disjoint():
    splits = load_splits()
    fit_end = splits["fit"][TIME_COLUMN].max()
    validation_start = splits["validation"][TIME_COLUMN].min()
    reference_start = splits["reference"][TIME_COLUMN].min()
    production_start = splits["production"][TIME_COLUMN].min()
    assert fit_end <= validation_start <= reference_start <= production_start
    total = sum(len(frame) for frame in splits.values())
    assert total == 45312


def test_production_batches_cover_the_window_in_order():
    splits = load_splits()
    batches = production_batches(splits["production"])
    assert len(batches) >= 10
    assert all(len(batch) <= BATCH_SIZE for batch in batches)
    assert sum(len(batch) for batch in batches) == len(splits["production"])
    starts = [batch[TIME_COLUMN].iloc[0] for batch in batches]
    assert starts == sorted(starts)
