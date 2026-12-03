"""The monitoring engine: reference profile, batch checks, alert rules.

At training time, build_reference_profile captures what "normal"
looks like: the reference window's feature distributions, the
model's prediction distribution on that window, and the model's
performance there. Every production batch is then scored against
that profile:

  data drift        PSI per feature (reference decile bins for
                    numeric features, category proportions for
                    'day'), plus a KS statistic per numeric feature
                    against a stored 1-in-10 reference subsample
  prediction drift  PSI on the predicted-probability distribution
  performance       accuracy, ROC AUC and log loss on the batch's
                    labels (labels are assumed to arrive with a
                    delay, which is the standard monitoring setup),
                    and the AUC drop versus the reference window

Alert rules (the thresholds live here and are repeated in the model
card, so a checker can see exactly what fires an alert):

  a feature counts as drifted at PSI >= 0.25
  CRITICAL  AUC drop >= 0.05, or >= 50% of features drifted
  WARNING   AUC drop >= 0.02, or >= 30% of features drifted,
            or prediction PSI >= 0.25
  STABLE    otherwise

Retraining is recommended after two consecutive CRITICAL batches:
one bad month can be an anomaly; two in a row is a regime change.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from src import drift
from src.data import labels
from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TIME_COLUMN,
)

DRIFTED_PSI = drift.PSI_SIGNIFICANT
AUC_DROP_WARNING = 0.02
AUC_DROP_CRITICAL = 0.05
DRIFTED_SHARE_WARNING = 0.30
DRIFTED_SHARE_CRITICAL = 0.50
PREDICTION_PSI_WARNING = 0.25
CONSECUTIVE_CRITICAL_FOR_RETRAINING = 2
REFERENCE_SAMPLE_STRIDE = 10


def classification_metrics(y_true, y_probability) -> dict:
    """Accuracy, ROC AUC and log loss for one window of data."""
    y_probability = np.asarray(y_probability, dtype=float)
    y_prediction = (y_probability >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_probability)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_prediction)), 4),
        "log_loss": round(
            float(log_loss(y_true, y_probability, labels=[0, 1])), 4
        ),
    }


def build_reference_profile(model, reference: pd.DataFrame) -> dict:
    """Capture the reference window as a JSON-serialisable profile."""
    probabilities = model.predict_proba(reference[FEATURE_COLUMNS])[:, 1]
    prediction_edges = drift.quantile_bin_edges(pd.Series(probabilities))
    numeric_bins: dict[str, list] = {}
    numeric_proportions: dict[str, list] = {}
    numeric_sample: dict[str, list] = {}
    for feature in NUMERIC_FEATURES:
        edges = drift.quantile_bin_edges(reference[feature])
        numeric_bins[feature] = edges.tolist()
        numeric_proportions[feature] = drift.binned_proportions(
            reference[feature], edges
        ).tolist()
        sample = reference[feature].iloc[::REFERENCE_SAMPLE_STRIDE]
        numeric_sample[feature] = [round(float(v), 6) for v in sample]
    return {
        "rows": int(len(reference)),
        "numeric_bins": numeric_bins,
        "numeric_reference_proportions": numeric_proportions,
        "numeric_reference_sample": numeric_sample,
        "categorical_proportions": {
            feature: drift.categorical_proportions(reference[feature])
            for feature in CATEGORICAL_FEATURES
        },
        "prediction_bin_edges": prediction_edges.tolist(),
        "prediction_reference_proportions": drift.binned_proportions(
            pd.Series(probabilities), prediction_edges
        ).tolist(),
        "reference_metrics": classification_metrics(
            labels(reference), probabilities
        ),
    }


def evaluate_batch(model, profile: dict, batch: pd.DataFrame, index: int) -> dict:
    """Score one production batch against the reference profile."""
    probabilities = model.predict_proba(batch[FEATURE_COLUMNS])[:, 1]
    y_true = labels(batch)

    feature_psi: dict[str, float] = {}
    feature_ks: dict[str, float] = {}
    for feature in NUMERIC_FEATURES:
        edges = np.array(profile["numeric_bins"][feature])
        feature_psi[feature] = round(
            drift.population_stability_index(
                np.array(profile["numeric_reference_proportions"][feature]),
                drift.binned_proportions(batch[feature], edges),
            ),
            4,
        )
        reference_sample = pd.Series(profile["numeric_reference_sample"][feature])
        feature_ks[feature] = round(
            drift.ks_statistic(reference_sample, batch[feature])["statistic"], 4
        )
    for feature in CATEGORICAL_FEATURES:
        feature_psi[feature] = round(
            drift.categorical_psi(
                profile["categorical_proportions"][feature], batch[feature]
            ),
            4,
        )

    prediction_psi = drift.population_stability_index(
        np.array(profile["prediction_reference_proportions"]),
        drift.binned_proportions(
            pd.Series(probabilities),
            np.array(profile["prediction_bin_edges"]),
        ),
    )

    metrics = classification_metrics(y_true, probabilities)
    reference_auc = profile["reference_metrics"]["roc_auc"]
    auc_drop = round(reference_auc - metrics["roc_auc"], 4)
    drifted = [f for f, value in feature_psi.items() if value >= DRIFTED_PSI]
    drifted_share = round(len(drifted) / len(feature_psi), 4)

    reasons: list[str] = []
    if auc_drop >= AUC_DROP_CRITICAL:
        reasons.append(
            f"ROC AUC dropped {auc_drop:.3f} from the reference "
            f"{reference_auc:.3f} (critical at {AUC_DROP_CRITICAL})"
        )
    elif auc_drop >= AUC_DROP_WARNING:
        reasons.append(
            f"ROC AUC dropped {auc_drop:.3f} from the reference "
            f"{reference_auc:.3f} (warning at {AUC_DROP_WARNING})"
        )
    if drifted_share >= DRIFTED_SHARE_CRITICAL:
        reasons.append(
            f"{drifted_share:.0%} of features drifted "
            f"(critical at {DRIFTED_SHARE_CRITICAL:.0%}): "
            + ", ".join(sorted(drifted))
        )
    elif drifted_share >= DRIFTED_SHARE_WARNING:
        reasons.append(
            f"{drifted_share:.0%} of features drifted "
            f"(warning at {DRIFTED_SHARE_WARNING:.0%}): "
            + ", ".join(sorted(drifted))
        )
    if prediction_psi >= PREDICTION_PSI_WARNING:
        reasons.append(
            f"prediction PSI {prediction_psi:.3f} "
            f"(warning at {PREDICTION_PSI_WARNING})"
        )

    if auc_drop >= AUC_DROP_CRITICAL or drifted_share >= DRIFTED_SHARE_CRITICAL:
        status = "CRITICAL"
    elif reasons:
        status = "WARNING"
    else:
        status = "STABLE"

    return {
        "batch": index,
        "rows": int(len(batch)),
        "time_start": round(float(batch[TIME_COLUMN].iloc[0]), 4),
        "time_end": round(float(batch[TIME_COLUMN].iloc[-1]), 4),
        "status": status,
        "reasons": reasons,
        "feature_psi": feature_psi,
        "feature_ks": feature_ks,
        "drifted_features": sorted(drifted),
        "drifted_share": drifted_share,
        "prediction_psi": round(float(prediction_psi), 4),
        "metrics": metrics,
        "auc_drop": auc_drop,
        "positive_rate": round(float(y_true.mean()), 4),
    }


def apply_retraining_rule(ledger: list[dict]) -> list[dict]:
    """Latch the retraining recommendation after consecutive CRITICALs.

    Adds 'consecutive_critical' and 'retraining_recommended' to each
    entry in place and returns the ledger.
    """
    consecutive = 0
    latched_at = None
    for entry in ledger:
        consecutive = consecutive + 1 if entry["status"] == "CRITICAL" else 0
        entry["consecutive_critical"] = consecutive
        if (
            latched_at is None
            and consecutive >= CONSECUTIVE_CRITICAL_FOR_RETRAINING
        ):
            latched_at = entry["batch"]
        entry["retraining_recommended"] = latched_at is not None
        entry["retraining_first_recommended_at_batch"] = latched_at
    return ledger
