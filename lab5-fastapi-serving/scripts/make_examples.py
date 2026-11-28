"""Capture example requests and responses from the real app.

Uses FastAPI's TestClient against the trained artifact and writes
sample_output/example_requests.json and
sample_output/example_responses.json: two single predictions (one per
class), one batch request, and one rejected request with its 422
body, so the README's claims can be checked against captured output.

Run from the project root, after src.train:
    python scripts/make_examples.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from app.main import app

LOW = {
    "age": 25,
    "workclass": "Private",
    "education": "HS-grad",
    "marital_status": "Never-married",
    "occupation": "Handlers-cleaners",
    "relationship": "Own-child",
    "race": "Black",
    "sex": "Female",
    "capital_gain": 0,
    "capital_loss": 0,
    "hours_per_week": 35,
    "native_country": "United-States",
}

HIGH = {
    "age": 50,
    "workclass": "Self-emp-inc",
    "education": "Masters",
    "marital_status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital_gain": 15024,
    "capital_loss": 0,
    "hours_per_week": 60,
    "native_country": "United-States",
}

INVALID = dict(LOW, age=12, workclass="Martian-gov")


def main() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        low = client.post("/predict", json=LOW)
        high = client.post("/predict", json=HIGH)
        batch = client.post(
            "/predict/batch", json={"instances": [LOW, HIGH]}
        )
        invalid = client.post("/predict", json=INVALID)

    requests_doc = {
        "predict_low_income_profile": LOW,
        "predict_high_income_profile": HIGH,
        "predict_batch": {"instances": [LOW, HIGH]},
        "predict_invalid": INVALID,
    }
    responses_doc = {
        "health": {"status_code": health.status_code, "body": health.json()},
        "predict_low_income_profile": {
            "status_code": low.status_code,
            "body": low.json(),
        },
        "predict_high_income_profile": {
            "status_code": high.status_code,
            "body": high.json(),
        },
        "predict_batch": {
            "status_code": batch.status_code,
            "body": batch.json(),
        },
        "predict_invalid": {
            "status_code": invalid.status_code,
            "body": invalid.json(),
        },
    }
    out_dir = PROJECT_ROOT / "sample_output"
    (out_dir / "example_requests.json").write_text(
        json.dumps(requests_doc, indent=2) + "\n"
    )
    (out_dir / "example_responses.json").write_text(
        json.dumps(responses_doc, indent=2) + "\n"
    )
    print("wrote sample_output/example_requests.json")
    print("wrote sample_output/example_responses.json")


if __name__ == "__main__":
    main()
