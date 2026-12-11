"""FastAPI back end for the Term Deposit Subscription Predictor.

Serves the single-page front end from frontend/ and a small JSON API over the
already-fitted models in artifacts/bundle.joblib. The bundle is loaded once at
start-up; nothing is trained or tuned at request time.

    GET  /api/options   dropdown choices and slider ranges
    POST /api/predict   score one customer with all five models
    GET  /api/results   the Scenario A and Scenario B metric tables
    GET  /api/health    liveness probe

Run locally:  uvicorn server:app --port 7860
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from model_utils import (FEATURE_NAMES, linear_contributions, predict_one,
                         validate_record)

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
BUNDLE_PATH = ROOT / "artifacts" / "bundle.joblib"

app = FastAPI(
    title="Term Deposit Subscription Predictor",
    description="Five machine-learning models compared on the UCI Bank "
                "Marketing data. Educational demonstration only.",
    version="1.0.0",
)

BUNDLE: dict[str, Any] = joblib.load(BUNDLE_PATH)

# Slider bounds. Age and balance are widened past the training range so the
# form does not silently clip an unusual customer; the models still only ever
# see the binned value.
SLIDERS = {
    "age":      {"min": 18, "max": 95, "step": 1, "default": 41},
    "balance":  {"min": -2000, "max": 20000, "step": 50, "default": 1500},
    "day":      {"min": 1, "max": 31, "step": 1, "default": 15},
    "campaign": {"min": 1, "max": 30, "step": 1, "default": 1},
    "pdays":    {"min": -1, "max": 900, "step": 1, "default": -1},
    "previous": {"min": 0, "max": 25, "step": 1, "default": 0},
}

SCENARIO_A = "A random 60/20/20"
SCENARIO_B = "B time-ordered 70/15/15"


class Customer(BaseModel):
    """One customer, in the raw column names of the UCI dataset."""
    age: int = Field(..., ge=18, le=120)
    job: str
    marital: str
    education: str
    default: str
    balance: float
    housing: str
    loan: str
    contact: str
    day: int = Field(..., ge=1, le=31)
    month: str
    campaign: int = Field(..., ge=1)
    pdays: int = Field(..., ge=-1)
    previous: int = Field(..., ge=0)
    poutcome: str


def _clean(value: Any) -> Any:
    """JSON has no NaN or Infinity; send null instead."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "models": list(BUNDLE["models"])}


@app.get("/api/options")
def options() -> dict:
    """Everything the form needs to build itself."""
    choices = {key: list(values) for key, values in BUNDLE["choices"].items()}
    return {
        "choices": choices,
        "sliders": SLIDERS,
        "models": [
            {"model": name,
             "threshold": float(spec["threshold"]),
             "kind": ("probability" if spec["kind"] != "svm_decision"
                      else "decision_value")}
            for name, spec in BUNDLE["models"].items()
        ],
        "base_rate": BUNDLE["base_rate"],
        "dataset_rows": BUNDLE["audit"]["raw_rows"],
        "test_rows": int(BUNDLE["metrics"]["scenario_a_summary"]["test_rows"]),
    }


@app.post("/api/predict")
def predict(customer: Customer) -> dict:
    """Score one customer with all five models."""
    record = customer.model_dump()

    message = validate_record(record)
    if message:
        raise HTTPException(status_code=422, detail=message)

    for field, allowed in BUNDLE["choices"].items():
        value = str(record.get(field, "")).strip().lower()
        if field in record and value not in allowed:
            raise HTTPException(
                status_code=422,
                detail=f"'{record[field]}' is not a known {field}. "
                       f"Choose one of: {', '.join(allowed)}.")
        if field in record:
            record[field] = value

    features, results = predict_one(BUNDLE, record)
    rows, bias, total = linear_contributions(BUNDLE, features)

    for item in results:
        for key in ("score", "threshold", "percentile", "threshold_percentile"):
            item[key] = _clean(item[key])

    return {
        "votes": sum(1 for item in results if item["yes"]),
        "model_count": len(results),
        "features": {name: str(features.iloc[0][name]) for name in FEATURE_NAMES},
        "models": results,
        "contributions": {"rows": rows, "bias": bias, "total": total},
        "base_rate": BUNDLE["base_rate"],
    }


def _scenario_rows(frame: pd.DataFrame, scenario: str) -> list[dict]:
    """The selected-threshold row per model, plus the two baselines."""
    wanted = frame[frame["scenario"] == scenario].copy()
    wanted = wanted[wanted["model"].str.endswith(" selected")
                    | wanted["model"].str.startswith("Always")]
    wanted["model"] = wanted["model"].str.replace(" selected", "", regex=False)
    keep = ["model", "threshold", "F1_yes", "precision_yes", "recall_yes",
            "ROC_AUC", "average_precision", "accuracy", "TP", "FP", "FN", "TN"]
    wanted = wanted[[c for c in keep if c in wanted.columns]]
    return [{k: _clean(v) for k, v in row.items()}
            for row in wanted.to_dict("records")]


@app.get("/api/results")
def results() -> dict:
    """The two evaluation scenarios, read from results/final."""
    path = ROOT / "results" / "final" / "final_results_all_scenarios.csv"
    if not path.is_file():
        raise HTTPException(status_code=503,
                            detail="results/final/final_results_all_scenarios.csv "
                                   "is missing on the server.")
    frame = pd.read_csv(path)

    # Subscriber share per partition, which is the whole point of Scenario B.
    # Scenario A is stratified, so every partition carries the base rate; B is
    # cut in time order, so the share drifts from 5.8% to 40.7%.
    summary_a = BUNDLE["metrics"].get("scenario_a_summary", {})
    summary_b = BUNDLE["metrics"].get("scenario_b_summary", {})
    base = round(100 * float(summary_a.get("eda", {}).get(
        "yes_rate", BUNDLE["base_rate"])), 1)
    shares = {
        "A": {"train": base, "validation": base, "test": base},
        "B": {row["split"]: round(100 * float(row["yes_rate"]), 1)
              for row in summary_b.get("split", [])},
    }
    thresholds = {
        "A": summary_a.get("thresholds", {}),
        "B": summary_b.get("thresholds", {}),
    }

    return {
        "thresholds": thresholds,
        "scenarios": {
            "A": {"label": "Scenario A — random 60/20/20",
                  "rows": _scenario_rows(frame, SCENARIO_A)},
            "B": {"label": "Scenario B — time-ordered 70/15/15",
                  "rows": _scenario_rows(frame, SCENARIO_B)},
        },
        "shares": shares,
    }


# ---------------------------------------------------------------- front end
if FRONTEND.is_dir():
    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(FRONTEND / "index.html")

    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
else:  # pragma: no cover - only if the folder is missing from a deployment
    @app.get("/")
    def missing() -> JSONResponse:
        return JSONResponse(
            {"error": "frontend/ not found next to server.py."},
            status_code=500)
