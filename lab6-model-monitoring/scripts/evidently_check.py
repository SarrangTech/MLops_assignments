"""Cross-check the home-grown drift numbers with Evidently AI.

The course monitoring lab is built around Evidently. This project
implements the drift statistics directly (src/drift.py) so the
pipeline stays light and fully testable; this script runs the
equivalent Evidently data-drift report - reference window versus the
final production batch - and saves its dataset-level verdict next
to ours, so the two implementations can be compared on the same
data.

Evidently is an optional dependency (requirements-optional.txt); it
is deliberately not part of the core pipeline or CI.

Run from the project root:  python scripts/evidently_check.py
Writes reports/evidently_summary.json.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_splits, production_batches  # noqa: E402
from src.features import FEATURE_COLUMNS  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"


def find_drift_result(report_dict: dict) -> dict:
    """Pull the dataset drift fields out of an Evidently report dict."""
    for metric in report_dict.get("metrics", []):
        result = metric.get("result", {})
        if "drift_share" in result:
            return {
                "dataset_drift": result.get("dataset_drift"),
                "drift_share": result.get("drift_share"),
                "number_of_columns": result.get("number_of_columns"),
                "number_of_drifted_columns": result.get(
                    "number_of_drifted_columns"
                ),
            }
    return {}


def main() -> None:
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError:
        raise SystemExit(
            "evidently is not installed: pip install -r "
            "requirements-optional.txt"
        )

    splits = load_splits()
    reference = splits["reference"][FEATURE_COLUMNS].copy()
    batches = production_batches(splits["production"])
    current = batches[-1][FEATURE_COLUMNS].copy()
    for frame in (reference, current):
        frame["day"] = frame["day"].astype(str)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    summary = {
        "comparison": "reference window vs final production batch",
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        **find_drift_result(report.as_dict()),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "evidently_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
