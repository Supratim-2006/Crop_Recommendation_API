# -*- coding: utf-8 -*-
"""
Crop Recommendation API
=======================
Predicts the best crop to grow based on soil and climate inputs.

Run locally:
    uvicorn main:app --reload --port 8000

Endpoints:
    GET  /              → health check
    GET  /docs          → interactive Swagger UI
    POST /predict       → single prediction
    POST /predict/batch → batch predictions
"""

import joblib
import json
import numpy as np
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator


BASE_DIR   = Path(__file__).parent
model      = joblib.load(BASE_DIR / "crop_model.joblib")
with open(BASE_DIR / "model_meta.json") as f:
    meta = json.load(f)

FEATURES   = meta["features"]   # ['N','P','K','temperature','humidity','ph','rainfall']
CLASSES    = meta["classes"]
ACCURACY   = meta["accuracy"]


app = FastAPI(
    title="🌾 Crop Recommendation API",
    description="""
Predicts the most suitable crop to grow based on soil nutrients and climate data.

## Input Features
| Feature | Description | Typical Range |
|---------|-------------|---------------|
| N | Nitrogen content in soil (kg/ha) | 0 – 140 |
| P | Phosphorus content in soil (kg/ha) | 5 – 145 |
| K | Potassium content in soil (kg/ha) | 5 – 205 |
| temperature | Temperature in deg C | 8 – 44 |
| humidity | Relative humidity in % | 14 – 100 |
| ph | Soil pH | 3.5 – 10 |
| rainfall | Annual rainfall in mm | 20 – 300 |

## Model
- **Algorithm**: Random Forest (300 trees)
- **Accuracy**: 99.32% on test set
- **Classes**: 22 crops
    """,
    version="1.0.0",
)

# Allow all origins (for local testing / frontend integration)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SoilInput(BaseModel):
    N:           float = Field(..., ge=0,   le=200,  description="Nitrogen (kg/ha)",          example=90)
    P:           float = Field(..., ge=0,   le=200,  description="Phosphorus (kg/ha)",         example=42)
    K:           float = Field(..., ge=0,   le=250,  description="Potassium (kg/ha)",          example=43)
    temperature: float = Field(..., ge=0,   le=55,   description="Temperature (deg C)",           example=21.0)
    humidity:    float = Field(..., ge=0,   le=100,  description="Relative humidity (%)",      example=82.0)
    ph:          float = Field(..., ge=0,   le=14,   description="Soil pH",                    example=6.5)
    rainfall:    float = Field(..., ge=0,   le=500,  description="Annual rainfall (mm)",       example=210.0)

    @field_validator("ph")
    @classmethod
    def ph_range(cls, v):
        if not (0 <= v <= 14):
            raise ValueError("pH must be between 0 and 14")
        return v


class PredictionResult(BaseModel):
    recommended_crop: str
    confidence:       float
    top_5: List[dict]
    input_received: dict


class BatchInput(BaseModel):
    samples: List[SoilInput] = Field(..., min_length=1, max_length=100)


class BatchResult(BaseModel):
    predictions: List[str]
    confidences: List[float]
    count: int


class HealthResponse(BaseModel):
    status:   str
    model:    str
    accuracy: float
    crops:    List[str]
    features: List[str]



@app.get("/", response_model=HealthResponse, tags=["Health"])
def root():
    """Health check — confirms the API is running and shows model info."""
    return HealthResponse(
        status   = "✅ API is running",
        model    = "RandomForest (300 trees)",
        accuracy = ACCURACY,
        crops    = CLASSES,
        features = FEATURES,
    )


@app.post("/predict", response_model=PredictionResult, tags=["Prediction"])
def predict(data: SoilInput):
    """
    **Single prediction** — given one set of soil + climate readings,
    returns the recommended crop with confidence scores.
    """
    X = np.array([[
        data.N, data.P, data.K,
        data.temperature, data.humidity,
        data.ph, data.rainfall
    ]])

    try:
        pred_class = model.predict(X)[0]
        proba      = model.predict_proba(X)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {e}")

    # Build top-5 list
    class_proba = sorted(
        zip(CLASSES, proba.tolist()),
        key=lambda x: x[1],
        reverse=True
    )
    top5 = [{"crop": c, "confidence": round(p, 4)} for c, p in class_proba[:5]]
    confidence = round(float(proba[CLASSES.index(pred_class)]), 4)

    return PredictionResult(
        recommended_crop = pred_class,
        confidence       = confidence,
        top_5            = top5,
        input_received   = data.model_dump(),
    )


@app.post("/predict/batch", response_model=BatchResult, tags=["Prediction"])
def predict_batch(data: BatchInput):
    """
    **Batch prediction** — send up to 100 samples at once.
    Returns a list of recommended crops and confidence scores.
    """
    rows = [
        [s.N, s.P, s.K, s.temperature, s.humidity, s.ph, s.rainfall]
        for s in data.samples
    ]
    X = np.array(rows)

    try:
        preds  = model.predict(X).tolist()
        probas = model.predict_proba(X)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {e}")

    confidences = [
        round(float(probas[i][CLASSES.index(preds[i])]), 4)
        for i in range(len(preds))
    ]

    return BatchResult(
        predictions = preds,
        confidences = confidences,
        count       = len(preds),
    )


@app.get("/crops", tags=["Info"])
def list_crops():
    """Returns the list of all 22 crops the model can predict."""
    return {"crops": CLASSES, "total": len(CLASSES)}


@app.get("/features", tags=["Info"])
def list_features():
    """Returns the expected input features and their descriptions."""
    return {
        "features": [
            {"name": "N",           "description": "Nitrogen content in soil",  "unit": "kg/ha",  "range": "0–140"},
            {"name": "P",           "description": "Phosphorus content in soil", "unit": "kg/ha",  "range": "5–145"},
            {"name": "K",           "description": "Potassium content in soil",  "unit": "kg/ha",  "range": "5–205"},
            {"name": "temperature", "description": "Temperature",                "unit": "deg C",     "range": "8–44"},
            {"name": "humidity",    "description": "Relative humidity",          "unit": "%",      "range": "14–100"},
            {"name": "ph",          "description": "Soil pH",                    "unit": "pH",     "range": "3.5–10"},
            {"name": "rainfall",    "description": "Annual rainfall",            "unit": "mm",     "range": "20–300"},
        ]
    }