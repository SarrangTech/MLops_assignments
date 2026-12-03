"""SVG charts for the monitoring report (matplotlib, no display needed).

SVG is used so the charts are plain text files that live in the
repo next to the numbers they visualise.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.features import FEATURE_COLUMNS  # noqa: E402


def performance_timeline(ledger: list[dict], reference_auc: float, path: Path):
    """ROC AUC per batch against the reference level and alert floors."""
    batches = [entry["batch"] for entry in ledger]
    aucs = [entry["metrics"]["roc_auc"] for entry in ledger]
    figure, axis = plt.subplots(figsize=(9, 3.6))
    axis.plot(batches, aucs, marker="o", linewidth=1.6, label="batch ROC AUC")
    axis.axhline(
        reference_auc, color="green", linestyle="--", linewidth=1.2,
        label=f"reference AUC {reference_auc:.3f}",
    )
    axis.axhline(
        reference_auc - 0.02, color="orange", linestyle=":", linewidth=1.2,
        label="warning floor (drop 0.02)",
    )
    axis.axhline(
        reference_auc - 0.05, color="red", linestyle=":", linewidth=1.2,
        label="critical floor (drop 0.05)",
    )
    axis.set_xlabel("production batch (chronological)")
    axis.set_ylabel("ROC AUC")
    axis.set_title("Model performance across the production replay")
    axis.legend(loc="best", fontsize=8)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, format="svg")
    plt.close(figure)


def drift_timeline(ledger: list[dict], path: Path):
    """Share of drifted features and prediction PSI per batch."""
    batches = [entry["batch"] for entry in ledger]
    shares = [entry["drifted_share"] for entry in ledger]
    prediction_psi = [entry["prediction_psi"] for entry in ledger]
    figure, axis = plt.subplots(figsize=(9, 3.6))
    axis.bar(batches, shares, color="#4c78a8", label="share of features drifted")
    axis.plot(
        batches, prediction_psi, color="#e45756", marker="s", linewidth=1.4,
        label="prediction PSI",
    )
    axis.axhline(0.30, color="orange", linestyle=":", linewidth=1.2,
                 label="drifted-share warning (0.30)")
    axis.axhline(0.50, color="red", linestyle=":", linewidth=1.2,
                 label="drifted-share critical (0.50)")
    axis.set_xlabel("production batch (chronological)")
    axis.set_ylabel("share / PSI")
    axis.set_title("Drift across the production replay")
    axis.legend(loc="best", fontsize=8)
    axis.grid(alpha=0.3, axis="y")
    figure.tight_layout()
    figure.savefig(path, format="svg")
    plt.close(figure)


def worst_batch_psi(ledger: list[dict], path: Path):
    """Per-feature PSI bars for the batch with the highest drift share."""
    worst = max(ledger, key=lambda entry: entry["drifted_share"])
    features = [f for f in FEATURE_COLUMNS if f in worst["feature_psi"]]
    values = [worst["feature_psi"][f] for f in features]
    figure, axis = plt.subplots(figsize=(9, 3.4))
    colors = ["#e45756" if v >= 0.25 else "#4c78a8" for v in values]
    axis.barh(features, values, color=colors)
    axis.axvline(0.10, color="orange", linestyle=":", linewidth=1.2,
                 label="moderate (0.10)")
    axis.axvline(0.25, color="red", linestyle=":", linewidth=1.2,
                 label="significant (0.25)")
    axis.set_xlabel("PSI vs the reference window")
    axis.set_title(
        f"Feature PSI in the most drifted batch (batch {worst['batch']})"
    )
    axis.legend(loc="best", fontsize=8)
    axis.grid(alpha=0.3, axis="x")
    figure.tight_layout()
    figure.savefig(path, format="svg")
    plt.close(figure)
