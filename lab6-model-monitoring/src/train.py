"""Train the electricity market direction model and its monitor profile.

Candidates are compared on the validation window (the last part of
the training period, still chronological). The winner is refitted on
fit + validation, scored once on the reference window, and saved
together with the reference profile the monitoring engine compares
production batches against. The production window is never touched
here: it belongs to the monitoring replay.

Run from the project root:  python -m src.train
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import DATA_PATH, describe_splits, labels, load_splits
from src.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES
from src.monitoring import build_reference_profile, classification_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
CARD_PATH = ARTIFACTS_DIR / "model_card.json"


def snapshot_sha256() -> str | None:
    """Checksum of the pinned dataset snapshot, if it is present."""
    if not DATA_PATH.exists():
        return None
    return hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()


def build_candidates() -> dict[str, Pipeline]:
    """The three candidate pipelines, each with its own preprocessing."""
    scaled = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    plain = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    dense = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return {
        "logistic_regression": Pipeline(
            [("features", scaled), ("model", LogisticRegression(max_iter=1000))]
        ),
        "random_forest": Pipeline(
            [
                ("features", plain),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("features", dense),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.08, max_iter=300, random_state=42
                    ),
                ),
            ]
        ),
    }


def validation_auc(model, frame) -> float:
    probabilities = model.predict_proba(frame[FEATURE_COLUMNS])[:, 1]
    return classification_metrics(labels(frame), probabilities)["roc_auc"]


def main() -> None:
    splits = load_splits()
    fit, validation, reference = (
        splits["fit"],
        splits["validation"],
        splits["reference"],
    )

    scores: dict[str, float] = {}
    fitted: dict[str, Pipeline] = {}
    for name, candidate in build_candidates().items():
        candidate.fit(fit[FEATURE_COLUMNS], labels(fit))
        scores[name] = validation_auc(candidate, validation)
        fitted[name] = candidate
        print(f"candidate {name}: validation ROC AUC {scores[name]:.4f}")

    selected_name = max(scores, key=scores.get)
    print(f"selected on validation: {selected_name}")

    import pandas as pd

    train_full = pd.concat([fit, validation], ignore_index=True)
    model = build_candidates()[selected_name]
    model.fit(train_full[FEATURE_COLUMNS], labels(train_full))

    profile = build_reference_profile(model, reference)
    print(f"reference window metrics: {profile['reference_metrics']}")

    card = {
        "model_name": selected_name,
        "task": (
            "Predict whether the NSW electricity price moves UP or DOWN "
            "in the next half-hour period (ELEC2 market data)."
        ),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": {
            "name": "Electricity (ELEC2)",
            "source": "OpenML dataset 'electricity', version 1",
            "snapshot_file": "data/electricity.csv",
            "snapshot_sha256": snapshot_sha256(),
            "splits": describe_splits(splits),
        },
        "features": FEATURE_COLUMNS,
        "selection": {
            "validation_roc_auc": scores,
            "selected": selected_name,
            "rule": "highest validation ROC AUC; refit on fit + validation",
        },
        "reference_profile": profile,
        "monitoring_thresholds": {
            "drifted_feature_psi": 0.25,
            "auc_drop_warning": 0.02,
            "auc_drop_critical": 0.05,
            "drifted_share_warning": 0.30,
            "drifted_share_critical": 0.50,
            "prediction_psi_warning": 0.25,
            "consecutive_critical_for_retraining": 2,
        },
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    CARD_PATH.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {MODEL_PATH}")
    print(f"wrote {CARD_PATH}")


if __name__ == "__main__":
    main()
