"""Train candidate income classifiers, select on validation, ship one.

Three pipelines are fitted on the training split and compared on the
validation split by ROC AUC. The winner is scored once on the test
split and saved, together with a model card, under artifacts/:

- artifacts/model.joblib    the fitted scikit-learn pipeline
- artifacts/model_card.json name, version, data provenance, feature
                            contract, candidate scores and the test
                            metrics of the shipped model

Run from the project root:  python -m src.train
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import DATA_PATH, describe_splits, load_splits
from src.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
CARD_PATH = ARTIFACTS_DIR / "model_card.json"

MODEL_NAME = "adult-income-classifier"
MODEL_VERSION = "1.0.0"
DECISION_THRESHOLD = 0.5
RANDOM_SEED = 42


def build_candidates() -> dict[str, Pipeline]:
    """The three candidate pipelines, each with its own preprocessing."""
    one_hot = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             CATEGORICAL_FEATURES),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )
    scaled = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocess", scaled),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocess", one_hot),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("preprocess", one_hot),
                (
                    "model",
                    HistGradientBoostingClassifier(random_state=RANDOM_SEED),
                ),
            ]
        ),
    }


def snapshot_sha256() -> str | None:
    """Checksum of the pinned dataset snapshot, if it is present."""
    if not DATA_PATH.exists():
        return None
    return hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()


def classification_metrics(y_true, y_probability) -> dict:
    """Thresholded and ranking metrics for one scored split."""
    y_predicted = (y_probability >= DECISION_THRESHOLD).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_probability)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_predicted)), 4),
        "precision": round(float(precision_score(y_true, y_predicted)), 4),
        "recall": round(float(recall_score(y_true, y_predicted)), 4),
        "f1": round(float(f1_score(y_true, y_predicted)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_predicted).tolist(),
    }


def main() -> None:
    splits = load_splits()
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    print(f"train rows: {len(train)}  validation rows: {len(validation)}"
          f"  test rows: {len(test)}")

    candidates = build_candidates()
    validation_scores = {}
    for name, pipeline in candidates.items():
        pipeline.fit(train[FEATURE_COLUMNS], train["target"])
        probability = pipeline.predict_proba(validation[FEATURE_COLUMNS])[:, 1]
        auc = float(roc_auc_score(validation["target"], probability))
        validation_scores[name] = round(auc, 4)
        print(f"candidate {name}: validation ROC AUC {auc:.4f}")

    winner_name = max(validation_scores, key=validation_scores.get)
    winner = candidates[winner_name]
    print(f"selected on validation: {winner_name}")

    test_probability = winner.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    test_metrics = classification_metrics(test["target"], test_probability)
    print(f"test metrics (scored once): {json.dumps(test_metrics)}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner, MODEL_PATH)

    card = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "algorithm": winner_name,
        "trained_at_utc": datetime.now(UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "decision_threshold": DECISION_THRESHOLD,
        "dataset": {
            "name": "Adult (Census Income)",
            "source": "OpenML dataset 'adult', version 2",
            "snapshot_file": "data/adult.csv",
            "snapshot_sha256": snapshot_sha256(),
            "splits": describe_splits(splits),
        },
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "validation_roc_auc_by_candidate": validation_scores,
        "test_metrics": test_metrics,
        "library_versions": {"scikit-learn": sklearn.__version__},
    }
    CARD_PATH.write_text(json.dumps(card, indent=2) + "\n")
    print(f"wrote {MODEL_PATH}")
    print(f"wrote {CARD_PATH}")


if __name__ == "__main__":
    main()
