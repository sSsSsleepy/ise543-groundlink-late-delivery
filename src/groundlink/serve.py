"""Online prediction server for Vertex AI endpoints (custom container).

Request :  {"instances": [ {<raw joined shipment + dispatch-condition fields>}, ... ]}
Response:  {"predictions": [ {"ShipmentID", "late_probability", "LateDeliveryPrediction", "expected_transit_hours", "threshold"}, ... ]}

The server loads the bundle written by the training pipeline (AIP_STORAGE_URI) and applies the stored
preprocessing to each request - the same code path as batch inference.
"""
from __future__ import annotations

import logging
import os

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from . import prep
from .predictor import load_bundle, score_records

log = logging.getLogger("groundlink.serve")
logging.basicConfig(level=logging.INFO)
app = FastAPI(title="GroundLink late-delivery risk")
STATE: dict = {}
REQUIRED = ["ShipmentID", "ScheduledDispatchDateTime", "PromisedDeliveryDateTime"] + prep.CAT_COLS + prep.NUM_SHIP + prep.NUM_COND
OPTIONAL_NULL = ["ShipmentWeightKg", "ShipmentVolumeM3", "DCUtilizationPct", "CarrierCapacityUtilizationPct", "RouteTrafficIndex", "ForecastPrecipitationMm", "ForecastTemperatureC"]


def _download(uri: str, local: str) -> str:
    """Copy the model directory from Cloud Storage to local disk."""
    if not uri.startswith("gs://"):
        return uri
    from google.cloud import storage

    bucket_name, _, prefix = uri[5:].partition("/")
    os.makedirs(local, exist_ok=True)
    for blob in storage.Client().list_blobs(bucket_name, prefix=prefix.rstrip("/") + "/"):
        name = os.path.basename(blob.name)
        if name in ("preprocessor.joblib", "model.joblib", "metadata.json"):
            blob.download_to_filename(os.path.join(local, name))
    return local


@app.on_event("startup")
def _load():
    uri = os.environ.get("AIP_STORAGE_URI") or os.environ.get("MODEL_DIR", "/model")
    STATE["bundle"] = load_bundle(_download(uri, "/tmp/model"))
    meta = STATE["bundle"]["metadata"]
    log.info("loaded bundle trained on %s rows through %s; fixed threshold %.4f", meta["trained_rows"], meta["train_end"], meta["fixed_threshold"])


@app.get(os.environ.get("AIP_HEALTH_ROUTE", "/health"))
def health():
    return {"status": "ok" if "bundle" in STATE else "loading"}


@app.post(os.environ.get("AIP_PREDICT_ROUTE", "/predict"))
async def predict(request: Request):
    body = await request.json()
    instances = body.get("instances")
    if not isinstance(instances, list) or not instances:
        raise HTTPException(status_code=400, detail="body must contain a non-empty 'instances' list")
    df = pd.DataFrame(instances)
    missing = [c for c in REQUIRED if c not in df.columns and c not in OPTIONAL_NULL]
    if missing:
        raise HTTPException(status_code=400, detail=f"missing fields: {missing}")
    for c in OPTIONAL_NULL:
        if c not in df.columns:
            df[c] = None
    out = score_records(STATE["bundle"], df, policy="fixed")
    return {"predictions": [{"ShipmentID": r.ShipmentID, "late_probability": round(float(r.late_probability), 6), "LateDeliveryPrediction": int(r.LateDeliveryPrediction),
                             "expected_transit_hours": round(float(r.expected_transit_hours), 3), "threshold": round(float(r.threshold), 6)} for r in out.itertuples()]}
