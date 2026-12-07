"""
Task 4: Model Serving with FastAPI
Serves the registered model through /predict and /health endpoints.
Validates inputs: utilization values must be ≤ 100 and battery discharge ≥ 0.
"""

import sys
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

sys.path.insert(0, str(Path(__file__).parent))

BASE_DIR   = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"

app = FastAPI(
    title="Microgrid Peak Demand Forecasting API",
    description=(
        "Forecasts the next hour's maximum net electrical demand (kW) "
        "for a university campus microgrid."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Load artefacts at startup
# ---------------------------------------------------------------------------
_preprocessing = None
_model         = None
_model_meta    = {}


def load_artefacts():
    global _preprocessing, _model, _model_meta
    prep_path  = MODELS_DIR / "preprocessing_pipeline.joblib"
    model_path = MODELS_DIR / "final_model.joblib"
    meta_path  = MODELS_DIR / "model_meta.json"

    if not prep_path.exists() or not model_path.exists():
        raise RuntimeError(
            "Model artefacts not found. Run the training pipeline first."
        )

    _preprocessing = joblib.load(prep_path)
    _model         = joblib.load(model_path)

    if meta_path.exists():
        with open(meta_path) as fh:
            _model_meta = json.load(fh)


@app.on_event("startup")
def startup_event():
    load_artefacts()


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    record_id:               Optional[str] = Field(None, description="Optional record identifier")
    building_occupancy:      float = Field(..., ge=10,  le=100,  description="Building occupancy (%)")
    laboratory_utilization:  float = Field(..., ge=0,   le=100,  description="Laboratory utilization (%)")
    ambient_temperature:     float = Field(..., ge=18,  le=46,   description="Ambient temperature (°C)")
    ac_utilization:          float = Field(..., ge=0,   le=100,  description="AC utilization (%)")
    server_load:             float = Field(..., ge=20,  le=100,  description="Server load (%)")
    expected_solar_output:   float = Field(..., ge=0,   le=200,  description="Expected solar output (kW)")
    battery_discharge_plan:  float = Field(..., ge=0,   le=100,  description="Battery discharge plan (kW)")
    working_day:             int   = Field(..., ge=0,   le=1,    description="Working day flag (0 or 1)")

    @field_validator("ac_utilization")
    @classmethod
    def validate_ac(cls, v):
        if v > 100:
            raise ValueError("ac_utilization cannot exceed 100%")
        return v

    @field_validator("laboratory_utilization")
    @classmethod
    def validate_lab(cls, v):
        if v > 100:
            raise ValueError("laboratory_utilization cannot exceed 100%")
        return v

    @field_validator("building_occupancy")
    @classmethod
    def validate_occupancy(cls, v):
        if v > 100:
            raise ValueError("building_occupancy cannot exceed 100%")
        return v

    @field_validator("server_load")
    @classmethod
    def validate_server(cls, v):
        if v > 100:
            raise ValueError("server_load cannot exceed 100%")
        return v

    @field_validator("battery_discharge_plan")
    @classmethod
    def validate_battery(cls, v):
        if v < 0:
            raise ValueError("battery_discharge_plan cannot be negative")
        return v

    model_config = {"json_schema_extra": {
        "example": {
            "record_id": "test_001",
            "building_occupancy": 75.0,
            "laboratory_utilization": 60.0,
            "ambient_temperature": 32.5,
            "ac_utilization": 80.0,
            "server_load": 65.0,
            "expected_solar_output": 90.0,
            "battery_discharge_plan": 20.0,
            "working_day": 1,
        }
    }}


class BatchPredictRequest(BaseModel):
    records: List[PredictRequest]


class PredictResponse(BaseModel):
    record_id:               Optional[str]
    predicted_peak_demand_kw: float
    model_name:              str


class BatchPredictResponse(BaseModel):
    predictions: List[PredictResponse]
    n_records:   int


class HealthResponse(BaseModel):
    status:     str
    model_name: str
    version:    str


# ---------------------------------------------------------------------------
# Internal prediction helper
# ---------------------------------------------------------------------------
RAW_FEATURES = [
    "building_occupancy",
    "laboratory_utilization",
    "ambient_temperature",
    "ac_utilization",
    "server_load",
    "expected_solar_output",
    "battery_discharge_plan",
    "working_day",
]


def _predict_records(records: list) -> list:
    rows = [
        {f: getattr(rec, f) for f in RAW_FEATURES}
        for rec in records
    ]
    df     = pd.DataFrame(rows)
    X      = _preprocessing.transform(df)
    preds  = _model.predict(X)
    preds  = np.maximum(10.0, preds)   # floor consistent with DGP

    model_name = _model_meta.get("model_name", type(_model).__name__)

    return [
        PredictResponse(
            record_id=rec.record_id,
            predicted_peak_demand_kw=round(float(p), 4),
            model_name=model_name,
        )
        for rec, p in zip(records, preds)
    ]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    """Check that the API is running and the model is loaded."""
    if _model is None or _preprocessing is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return HealthResponse(
        status="ok",
        model_name=_model_meta.get("model_name", type(_model).__name__),
        version="1.0.0",
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(request: PredictRequest):
    """
    Predict the peak net electrical demand (kW) for the next hour.

    Validation rules
    ----------------
    - Utilization fields (building_occupancy, laboratory_utilization,
      ac_utilization, server_load) must be in [0, 100].
    - battery_discharge_plan must be ≥ 0.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    results = _predict_records([request])
    return results[0]


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Prediction"])
def predict_batch(request: BatchPredictRequest):
    """Predict for a batch of records (up to 1 000)."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if len(request.records) > 1000:
        raise HTTPException(status_code=400, detail="Batch size must be ≤ 1 000")
    results = _predict_records(request.records)
    return BatchPredictResponse(predictions=results, n_records=len(results))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
