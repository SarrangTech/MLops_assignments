"""Lab 5: FastAPI serving for the Adult income classifier.

The service loads the pipeline trained by src.train once at startup
and serves it over HTTP:

- GET  /            service name, version and endpoint list
- GET  /health      liveness plus the loaded model identity
- GET  /model-info  the model card written at training time
                    (data provenance, candidate scores, test metrics)
- POST /predict     one census record in, label + probability out
- POST /predict/batch  up to 100 records in one request

Every prediction is written as one JSON line to logs/predictions.log
(timestamp, request id, endpoint, label, probability, latency), the
raw material a monitoring stage would consume. Invalid requests are
rejected by the schemas in app/schemas.py with a 422 and never reach
the model.

Configuration (environment variables):
- LAB5_MODEL_PATH: joblib artifact path.
  Defaults to artifacts/model.joblib in this project.
- LAB5_MODEL_CARD_PATH: model card path.
  Defaults to artifacts/model_card.json in this project.
"""

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import joblib
from fastapi import FastAPI, Request

from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    IncomeFeatures,
    Prediction,
)
from src.features import NEGATIVE_LABEL, POSITIVE_LABEL, frame_from_records

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(
    os.environ.get("LAB5_MODEL_PATH", PROJECT_ROOT / "artifacts" / "model.joblib")
)
CARD_PATH = Path(
    os.environ.get(
        "LAB5_MODEL_CARD_PATH", PROJECT_ROOT / "artifacts" / "model_card.json"
    )
)
LOG_PATH = PROJECT_ROOT / "logs" / "predictions.log"

_state: dict = {}

prediction_logger = logging.getLogger("lab5.predictions")
prediction_logger.setLevel(logging.INFO)
prediction_logger.propagate = False


def _configure_prediction_log() -> None:
    if prediction_logger.handlers:
        return
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(LOG_PATH)
    except OSError:
        handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    prediction_logger.addHandler(handler)


def load_model() -> None:
    """Load the trained pipeline and its model card into memory."""
    _configure_prediction_log()
    _state["model"] = joblib.load(MODEL_PATH)
    _state["card"] = json.loads(CARD_PATH.read_text())


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield
    _state.clear()


app = FastAPI(
    title="Lab 5 - Adult Income Classifier Serving",
    description=(
        "Serves the Adult (Census Income) classifier trained by "
        "src.train: predicts whether a person's income exceeds $50K."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request.state.request_id = uuid.uuid4().hex[:12]
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    return response


def _predict_records(records: list[dict]) -> list[Prediction]:
    card = _state["card"]
    frame = frame_from_records(records)
    probabilities = _state["model"].predict_proba(frame)[:, 1]
    threshold = float(card["decision_threshold"])
    return [
        Prediction(
            label=POSITIVE_LABEL if probability >= threshold else NEGATIVE_LABEL,
            income_over_50k=bool(probability >= threshold),
            probability=round(float(probability), 6),
            threshold=threshold,
            model_name=card["model_name"],
            model_version=card["model_version"],
        )
        for probability in probabilities
    ]


def _log_predictions(request: Request, endpoint: str,
                     predictions: list[Prediction], started: float) -> None:
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    for prediction in predictions:
        prediction_logger.info(
            json.dumps(
                {
                    "timestamp_utc": datetime.now(UTC).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                    "request_id": request.state.request_id,
                    "endpoint": endpoint,
                    "label": prediction.label,
                    "probability": prediction.probability,
                    "model_version": prediction.model_version,
                    "latency_ms": latency_ms,
                }
            )
        )


@app.get("/")
def root() -> dict:
    card = _state["card"]
    return {
        "service": "lab5-fastapi-serving",
        "model_name": card["model_name"],
        "model_version": card["model_version"],
        "endpoints": ["/health", "/model-info", "/predict", "/predict/batch", "/docs"],
    }


@app.get("/health")
def health() -> dict:
    card = _state.get("card", {})
    return {
        "status": "ok" if "model" in _state else "loading",
        "model_name": card.get("model_name"),
        "model_version": card.get("model_version"),
        "algorithm": card.get("algorithm"),
    }


@app.get("/model-info")
def model_info() -> dict:
    return _state["card"]


@app.post("/predict", response_model=Prediction)
def predict(features: IncomeFeatures, request: Request) -> Prediction:
    started = time.perf_counter()
    prediction = _predict_records([features.model_dump()])[0]
    _log_predictions(request, "/predict", [prediction], started)
    return prediction


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(body: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    started = time.perf_counter()
    records = [instance.model_dump() for instance in body.instances]
    predictions = _predict_records(records)
    _log_predictions(request, "/predict/batch", predictions, started)
    return BatchPredictResponse(predictions=predictions, count=len(predictions))
