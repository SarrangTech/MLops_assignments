"""Replay the production stream through the monitoring engine.

Loads the trained model and its reference profile from the model
card, walks the production window batch by batch in time order,
and writes the monitoring outputs to reports/:

  monitoring_ledger.csv / .json   one row per batch: drift,
                                   performance, status, reasons
  summary.md                       the human-readable report
  charts/*.svg                     performance and drift timelines

Exit code is 0 when the replay completes, even if batches are
CRITICAL: drift is a finding, not a pipeline failure. Pass
--fail-on-retraining to exit 1 when the retraining rule fires,
which is how a scheduler would page a human.

Run from the project root:  python -m src.run_monitoring
"""

import argparse
import csv
import json
from pathlib import Path

import joblib

from src import charts
from src.data import load_splits, production_batches
from src.monitoring import apply_retraining_rule, evaluate_batch
from src.train import CARD_PATH, MODEL_PATH

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"

LEDGER_FIELDS = [
    "batch",
    "rows",
    "time_start",
    "time_end",
    "status",
    "roc_auc",
    "accuracy",
    "log_loss",
    "auc_drop",
    "drifted_share",
    "drifted_features",
    "prediction_psi",
    "positive_rate",
    "consecutive_critical",
    "retraining_recommended",
]


def write_ledger_csv(ledger: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_FIELDS)
        writer.writeheader()
        for entry in ledger:
            writer.writerow(
                {
                    "batch": entry["batch"],
                    "rows": entry["rows"],
                    "time_start": entry["time_start"],
                    "time_end": entry["time_end"],
                    "status": entry["status"],
                    "roc_auc": entry["metrics"]["roc_auc"],
                    "accuracy": entry["metrics"]["accuracy"],
                    "log_loss": entry["metrics"]["log_loss"],
                    "auc_drop": entry["auc_drop"],
                    "drifted_share": entry["drifted_share"],
                    "drifted_features": ";".join(entry["drifted_features"]),
                    "prediction_psi": entry["prediction_psi"],
                    "positive_rate": entry["positive_rate"],
                    "consecutive_critical": entry["consecutive_critical"],
                    "retraining_recommended": entry["retraining_recommended"],
                }
            )


def write_summary(ledger: list[dict], card: dict, path: Path) -> None:
    profile = card["reference_profile"]
    reference = profile["reference_metrics"]
    counts = {"STABLE": 0, "WARNING": 0, "CRITICAL": 0}
    for entry in ledger:
        counts[entry["status"]] += 1
    first_alert = next(
        (e["batch"] for e in ledger if e["status"] != "STABLE"), None
    )
    retrain_batch = next(
        (
            e["retraining_first_recommended_at_batch"]
            for e in ledger
            if e["retraining_recommended"]
        ),
        None,
    )
    lines = [
        "# Monitoring summary",
        "",
        f"Model: {card['model_name']} "
        f"(reference ROC AUC {reference['roc_auc']:.4f}, "
        f"accuracy {reference['accuracy']:.4f} on "
        f"{profile['rows']} reference rows).",
        "",
        f"Batches replayed: {len(ledger)} "
        f"({sum(e['rows'] for e in ledger)} production rows).",
        f"STABLE: {counts['STABLE']} | WARNING: {counts['WARNING']} | "
        f"CRITICAL: {counts['CRITICAL']}.",
        f"First non-stable batch: {first_alert}.",
        f"Retraining first recommended at batch: {retrain_batch}.",
        "",
        "| batch | status | ROC AUC | AUC drop | drifted share | "
        "prediction PSI | retraining |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in ledger:
        lines.append(
            f"| {entry['batch']} | {entry['status']} | "
            f"{entry['metrics']['roc_auc']:.4f} | {entry['auc_drop']:.4f} | "
            f"{entry['drifted_share']:.2f} | {entry['prediction_psi']:.4f} | "
            f"{'YES' if entry['retraining_recommended'] else 'no'} |"
        )
    lines += ["", "## Alert reasons", ""]
    alerted = [e for e in ledger if e["reasons"]]
    if not alerted:
        lines.append("No batch raised an alert.")
    for entry in alerted:
        lines.append(f"- Batch {entry['batch']} ({entry['status']}):")
        for reason in entry["reasons"]:
            lines.append(f"  - {reason}")
    lines += [
        "",
        "Charts: charts/performance_timeline.svg, charts/drift_timeline.svg, "
        "charts/worst_batch_psi.svg.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fail-on-retraining",
        action="store_true",
        help="exit 1 if the retraining rule fired during the replay",
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists() or not CARD_PATH.exists():
        raise SystemExit("artifacts missing: run python -m src.train first")
    model = joblib.load(MODEL_PATH)
    card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
    profile = card["reference_profile"]

    splits = load_splits()
    batches = production_batches(splits["production"])
    ledger = [
        evaluate_batch(model, profile, batch, index)
        for index, batch in enumerate(batches)
    ]
    apply_retraining_rule(ledger)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "charts").mkdir(exist_ok=True)
    write_ledger_csv(ledger, REPORTS_DIR / "monitoring_ledger.csv")
    (REPORTS_DIR / "monitoring_ledger.json").write_text(
        json.dumps(ledger, indent=2) + "\n", encoding="utf-8"
    )
    write_summary(ledger, card, REPORTS_DIR / "summary.md")
    charts.performance_timeline(
        ledger,
        profile["reference_metrics"]["roc_auc"],
        REPORTS_DIR / "charts" / "performance_timeline.svg",
    )
    charts.drift_timeline(ledger, REPORTS_DIR / "charts" / "drift_timeline.svg")
    charts.worst_batch_psi(
        ledger, REPORTS_DIR / "charts" / "worst_batch_psi.svg"
    )

    for entry in ledger:
        print(
            f"batch {entry['batch']:>2}: {entry['status']:<8} "
            f"AUC {entry['metrics']['roc_auc']:.4f} "
            f"(drop {entry['auc_drop']:+.4f}) "
            f"drifted {entry['drifted_share']:.0%} "
            f"pred PSI {entry['prediction_psi']:.3f}"
        )
    retraining = any(e["retraining_recommended"] for e in ledger)
    print(f"retraining recommended: {retraining}")
    print(f"wrote reports to {REPORTS_DIR}")
    return 1 if (args.fail_on_retraining and retraining) else 0


if __name__ == "__main__":
    raise SystemExit(main())
