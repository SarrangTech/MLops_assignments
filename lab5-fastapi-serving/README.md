# Lab Assignment 5 - FastAPI: Model Serving API

**Lab implemented:** the FastAPI lab
(`Labs/API_Labs/FastAPI_Labs` in the course repo): training a
classifier, saving it, and exposing it as an API with FastAPI and
uvicorn, with interactive documentation at `/docs`.

**Project:** an original model-serving service for the Adult
(Census Income) dataset (OpenML 'adult' version 2, 48,842 records).
The task is binary classification: predict whether a person's income
exceeds $50K from 12 census features (4 numeric, 8 categorical).
A training stage compares three model pipelines on a validation
split and ships the winner with a model card; the FastAPI service
loads that artifact once at startup and serves it behind validated
endpoints, including batch scoring, a model-info endpoint that
returns the card, per-prediction logging, and a live serve check
that compares HTTP predictions against in-process ones.

## How the lab's modules map to this submission

| Course lab module (FastAPI_Labs) | Where it is implemented here |
|---|---|
| Train a classifier and save the model (`src/train.py`, `model/iris_model.pkl`) | `src/train.py` fits three candidate pipelines, selects one on validation ROC AUC, scores it once on the test split, and saves `artifacts/model.joblib` plus `artifacts/model_card.json` |
| Data handling for the model (`src/data.py`) | `src/data.py`: pinned dataset snapshot at `data/adult.csv`, cleaning (missing categories become an explicit `Unknown` category), seeded stratified 70/15/15 split |
| Serve the model with FastAPI (`src/main.py`) | `app/main.py`: the model is loaded once in the app lifespan; endpoints `/`, `/health`, `/model-info`, `/predict`, `/predict/batch` |
| Request handling and prediction (`src/predict.py`) | `app/schemas.py`: Pydantic request/response models generated from the feature contract in `src/features.py`; invalid categories, out-of-range numbers and missing fields are rejected with 422 before scoring |
| Interactive API documentation at `/docs` | Served by FastAPI at `/docs`; the generated OpenAPI specification from a live run is captured at `docs/openapi.json` |
| Testing the endpoints | `tests/` (12 tests, run with pytest) and `scripts/serve_check.py`, which starts the real uvicorn server and compares its HTTP predictions with in-process ones |

## How it works

1. **Feature contract** (`src/features.py`) - one definition of the
   model inputs shared by training and serving: column order, the
   API-field to dataset-column mapping, the accepted category
   domains, and the numeric ranges from the training data. The API
   schemas are generated from it, so the two sides cannot drift.
2. **Training** (`src/train.py`) - logistic regression, random
   forest and histogram gradient boosting, each behind its own
   preprocessing (one-hot encoding for categoricals, scaling where
   the model needs it). Selection is by validation ROC AUC only;
   the test split is scored once, after selection.
3. **Serving** (`app/main.py`) - uvicorn runs the FastAPI app; the
   pipeline and model card are loaded once at startup. Every
   prediction is appended as one JSON line to
   `logs/predictions.log` (timestamp, request id, endpoint, label,
   probability, latency), and every response carries an
   `X-Request-ID` header.

## Setup

Python 3.11 or 3.12. From this folder:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pinned versions that matter: fastapi 0.115.6, uvicorn 0.34.0,
pydantic 2.10.4, scikit-learn 1.5.2, pandas 2.2.3, numpy 1.26.4,
pytest 8.3.4. No network is needed: the dataset ships in the repo
as a pinned snapshot (`data/adult.csv`, taken from OpenML 'adult'
version 2 on 2026-11-27; its sha256 is recorded in the model card
on every training run). If the snapshot file is deleted, training
falls back to downloading the dataset from OpenML.

## Run steps

Train (produces `artifacts/model.joblib` and
`artifacts/model_card.json`):

```bash
python -m src.train
```

Run the tests:

```bash
python -m pytest
```

Start the server:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Score one record:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 50, "workclass": "Self-emp-inc", "education": "Masters",
       "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial",
       "relationship": "Husband", "race": "White", "sex": "Male",
       "capital_gain": 15024, "capital_loss": 0, "hours_per_week": 60,
       "native_country": "United-States"}'
```

Run the live serve check (starts its own server on port 8123,
compares HTTP vs in-process predictions, writes
`sample_output/serve_check.json`):

```bash
python scripts/serve_check.py
```

Regenerate the captured example requests and responses:

```bash
python scripts/make_examples.py
```

Optional, with Docker (the artifact must exist, so train first):

```bash
docker build -t lab5-serving .
docker run -p 8000:8000 lab5-serving
```

## What a successful run looks like

Training prints the split sizes, one validation score per candidate,
the selected model, and its test metrics. The run captured in
`sample_output/train.log` on 2026-11-27 gave:

- Splits: 34,189 train / 7,326 validation / 7,327 test rows.
- Validation ROC AUC: logistic regression 0.9098, random forest
  0.8973, histogram gradient boosting 0.9307 - gradient boosting
  selected.
- Test metrics, scored once: ROC AUC 0.9265, accuracy 0.8724,
  precision 0.7790, recall 0.6515, F1 0.7095, confusion matrix
  [[5250, 324], [611, 1142]].

`python -m pytest` reports **12 passed**. The serve check reports
`"status": "pass"` with max_abs_diff at rounding level (the API
rounds probabilities to 6 decimals; tolerance is 1e-6).

Example responses (full set in `sample_output/example_responses.json`):

- The high-income profile above returns probability 0.99871 and
  label `">50K"`; a young part-time profile returns 0.002385 and
  `"<=50K"`.
- A request with `age: 12` and an unknown workclass returns 422
  with per-field errors; it is never scored.

## Sample output

`sample_output/` holds the evidence of one full run, all generated
by the commands above:

- `train.log` - stdout and stderr of the training run.
- `metrics.json` - the model card written by that run (provenance,
  split sizes, candidate scores, test metrics).
- `example_requests.json` / `example_responses.json` - two single
  predictions (one per class), one batch request, and one rejected
  request with its 422 body, captured from the app itself.
- `serve_check.json` - the live serve check: health response, the
  scored test row, the HTTP prediction, and the in-process
  probability it was compared against.

## What differs from the course demo

- **Dataset and task:** Adult census income (48,842 records, mixed
  numeric and categorical features, imbalanced classes) instead of
  the 150-row Iris demo.
- **Model selection:** three pipelines compared on a held-out
  validation split instead of one decision tree fitted once; the
  test split is scored once, after selection.
- **A real feature contract:** training and serving share
  `src/features.py`; the API accepts exactly the categories and
  ranges training saw and rejects everything else with 422.
- **Serving depth:** batch endpoint (up to 100 records), a
  model-info endpoint serving the training card, per-prediction
  JSON logging, request ids, and a startup lifespan that loads the
  model once.
- **Verification:** 12 automated tests (including training/serving
  contract tests) and a serve check against a real HTTP server,
  plus a Dockerfile for the service.

## CI

`.github/workflows/lab5-ci.yml` in the repository root runs when
this folder changes: ruff and the test suite on Python 3.11 and
3.12 (training runs first, as above), then a job that runs the live
serve check and builds the Docker image.

## Layout

```
lab5-fastapi-serving/
  data/       adult.csv (pinned dataset snapshot, 48,842 rows)
  src/        features.py (contract), data.py (load/clean/split), train.py
  app/        main.py (FastAPI service), schemas.py (request/response models)
  tests/      test_api.py, test_training.py
  scripts/    serve_check.py, make_examples.py
  docs/       openapi.json (captured from a live run)
  sample_output/  train.log, metrics.json, example requests/responses, serve_check.json
  artifacts/  generated by training (gitignored): model.joblib, model_card.json
  Dockerfile, requirements.txt, ruff.toml
```
