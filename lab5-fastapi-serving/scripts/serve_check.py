"""Start the real server and check its HTTP predictions.

Starts uvicorn as a subprocess on a scratch port, waits for /health,
POSTs the first row of the test split to /predict, and compares the
returned probability with the in-process pipeline's probability for
the same row. Writes the outcome to sample_output/serve_check.json
(or a path given with --out) and exits non-zero on a mismatch.

Run from the project root, after src.train:
    python scripts/serve_check.py
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_splits
from src.features import FEATURE_COLUMNS

PORT = 8123
BASE = f"http://127.0.0.1:{PORT}"
TOLERANCE = 1e-6

COLUMN_TO_REQUEST = {
    "age": "age",
    "workclass": "workclass",
    "education": "education",
    "marital-status": "marital_status",
    "occupation": "occupation",
    "relationship": "relationship",
    "race": "race",
    "sex": "sex",
    "capital-gain": "capital_gain",
    "capital-loss": "capital_loss",
    "hours-per-week": "hours_per_week",
    "native-country": "native_country",
}


def http_json(method: str, path: str, payload: dict | None = None) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        BASE + path, data=data, headers=headers, method=method
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read())


def wait_for_health(timeout_s: int = 90) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            body = http_json("GET", "/health")
            if body.get("status") == "ok":
                return body
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError("server did not become healthy in time")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "sample_output" / "serve_check.json"),
    )
    args = parser.parse_args()

    test = load_splits()["test"]
    row = test.iloc[0]
    record = {
        COLUMN_TO_REQUEST[column]: (
            int(row[column]) if column in (
                "age", "capital-gain", "capital-loss", "hours-per-week"
            ) else str(row[column])
        )
        for column in FEATURE_COLUMNS
    }

    model = joblib.load(PROJECT_ROOT / "artifacts" / "model.joblib")
    expected = float(model.predict_proba(test[FEATURE_COLUMNS].iloc[[0]])[0, 1])

    env = dict(os.environ)
    bin_dir = str(Path(sys.executable).parent)
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    server = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "app.main:app",
            "--host", "127.0.0.1", "--port", str(PORT),
        ],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        health = wait_for_health()
        response = http_json("POST", "/predict", record)
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()

    difference = abs(response["probability"] - expected)
    result = {
        "health": health,
        "request": record,
        "http_prediction": response,
        "in_process_probability": round(expected, 6),
        "max_abs_diff": difference,
        "tolerance": TOLERANCE,
        "status": "pass" if difference <= TOLERANCE else "fail",
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
