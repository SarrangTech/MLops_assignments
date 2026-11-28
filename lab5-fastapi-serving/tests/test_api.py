"""API tests for the Lab 5 serving app.

The reference probabilities are computed in-process from the same
trained artifact the app serves, so the HTTP layer is checked against
the model itself, not against hardcoded numbers. Run src.train first
(artifacts/model.joblib must exist); CI does this before pytest.
"""

import joblib
import pytest
from fastapi.testclient import TestClient

from app.main import MODEL_PATH, app
from src.features import frame_from_records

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

SECOND = {
    "age": 50,
    "workclass": "Self-emp-inc",
    "education": "Masters",
    "marital_status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital_gain": 0,
    "capital_loss": 0,
    "hours_per_week": 60,
    "native_country": "United-States",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def in_process_probability(record: dict) -> float:
    model = joblib.load(MODEL_PATH)
    frame = frame_from_records([record])
    return float(model.predict_proba(frame)[0, 1])


def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_name"] == "adult-income-classifier"
    assert body["model_version"] == "1.0.0"
    assert body["algorithm"] in {
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    }


def test_model_info_matches_training_card(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    card = response.json()
    assert card["dataset"]["splits"]["train"]["rows"] > 30000
    assert card["test_metrics"]["roc_auc"] > 0.85
    assert set(card["validation_roc_auc_by_candidate"]) == {
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    }
    winner = card["algorithm"]
    assert card["validation_roc_auc_by_candidate"][winner] == max(
        card["validation_roc_auc_by_candidate"].values()
    )


def test_predict_matches_in_process_model(client):
    expected = in_process_probability(SAMPLE)
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body["probability"] == pytest.approx(expected, abs=1e-6)
    assert body["income_over_50k"] == (expected >= body["threshold"])
    assert body["label"] == (">50K" if expected >= body["threshold"] else "<=50K")
    assert response.headers["X-Request-ID"]


def test_batch_predict_matches_single_predictions(client):
    response = client.post(
        "/predict/batch", json={"instances": [SAMPLE, SECOND]}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    for record, prediction in zip(
        [SAMPLE, SECOND], body["predictions"], strict=True
    ):
        assert prediction["probability"] == pytest.approx(
            in_process_probability(record), abs=1e-6
        )


def test_predict_rejects_unknown_category(client):
    bad = dict(SAMPLE, workclass="Martian-gov")
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_rejects_out_of_range_age(client):
    bad = dict(SAMPLE, age=12)
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_rejects_missing_field(client):
    incomplete = {k: v for k, v in SAMPLE.items() if k != "education"}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_batch_rejects_empty_and_oversized(client):
    assert client.post("/predict/batch", json={"instances": []}).status_code == 422
    oversized = {"instances": [SAMPLE] * 101}
    assert client.post("/predict/batch", json=oversized).status_code == 422
