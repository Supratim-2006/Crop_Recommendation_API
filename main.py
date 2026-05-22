import joblib, json, numpy as np
from pathlib import Path
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent
model    = joblib.load(BASE_DIR / "crop_model.joblib")
with open(BASE_DIR / "model_meta.json") as f:
    meta = json.load(f)
FEATURES = meta["features"]
CLASSES  = meta["classes"]

app = FastAPI(title="Crop Recommendation API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class SoilInput(BaseModel):
    N:           float = Field(..., ge=0, le=200, example=90,    description="Nitrogen (kg/ha)")
    P:           float = Field(..., ge=0, le=200, example=42,    description="Phosphorus (kg/ha)")
    K:           float = Field(..., ge=0, le=250, example=43,    description="Potassium (kg/ha)")
    temperature: float = Field(..., ge=0, le=55,  example=21.0,  description="Temperature (°C)")
    humidity:    float = Field(..., ge=0, le=100, example=82.0,  description="Humidity (%)")
    ph:          float = Field(..., ge=0, le=14,  example=6.5,   description="Soil pH")
    rainfall:    float = Field(..., ge=0, le=500, example=210.0, description="Rainfall (mm)")

class BatchInput(BaseModel):
    samples: List[SoilInput]

@app.get("/")
def health():
    return {"status": "running", "model": "RandomForest", "accuracy": meta["accuracy"], "crops": CLASSES}

@app.post("/predict")
def predict(data: SoilInput):
    X = np.array([[data.N, data.P, data.K, data.temperature, data.humidity, data.ph, data.rainfall]])
    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    top5  = sorted(zip(CLASSES, proba.tolist()), key=lambda x: x[1], reverse=True)[:5]
    return {
        "recommended_crop": pred,
        "confidence": round(float(proba[CLASSES.index(pred)]), 4),
        "top_5": [{"crop": c, "confidence": round(p, 4)} for c, p in top5],
        "input": data.model_dump()
    }

@app.post("/predict/batch")
def predict_batch(data: BatchInput):
    X     = np.array([[s.N, s.P, s.K, s.temperature, s.humidity, s.ph, s.rainfall] for s in data.samples])
    preds = model.predict(X).tolist()
    proba = model.predict_proba(X)
    return {
        "predictions": preds,
        "confidences": [round(float(proba[i][CLASSES.index(preds[i])]), 4) for i in range(len(preds))],
        "count": len(preds)
    }

@app.get("/crops")
def list_crops():
    return {"crops": CLASSES, "total": len(CLASSES)}

@app.get("/features")
def list_features():
    descriptions = {
        "N": "Nitrogen content in soil (kg/ha)",
        "P": "Phosphorus content in soil (kg/ha)",
        "K": "Potassium content in soil (kg/ha)",
        "temperature": "Temperature in °C",
        "humidity": "Relative humidity in %",
        "ph": "Soil pH (0-14)",
        "rainfall": "Annual rainfall in mm"
    }
    return {"features": [{"name": f, "description": descriptions[f]} for f in FEATURES]}