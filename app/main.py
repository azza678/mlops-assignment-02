import os
import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import redis

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")
DECISION_THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))

REDIS_HOST = os.getenv("REDIS_HOST")
redis_client = None

if REDIS_HOST:
    redis_client = redis.Redis(
        host=REDIS_HOST,
        port=6379,
        decode_responses=True,
        socket_connect_timeout=2
    )

app = FastAPI(
    title="Breast Cancer Prediction API",
    version=MODEL_VERSION
)

MODEL_PATH = Path("artifacts/model.joblib")
MODEL_CARD_PATH = Path("artifacts/model_card.json")

model = joblib.load(MODEL_PATH)

with open(MODEL_CARD_PATH, "r") as file:
    model_card = json.load(file)

FEATURE_NAMES = model_card.get("feature_names", [])


class PredictionInput(BaseModel):
    features: list[float]


@app.get("/")
def home():
    return {
        "message": "ML Model API is running",
        "status": "success"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/model/info")
def model_info():
    return {
        "model_version": MODEL_VERSION,
        "model_family": model_card.get("model_family"),
        "decision_threshold": DECISION_THRESHOLD,
        "log_level": LOG_LEVEL
    }


@app.get("/stats")
def stats():
    if redis_client is None:
        return {"prediction_count": None, "redis": "disabled"}

    try:
        count = redis_client.get("prediction_count")
        return {
            "prediction_count": int(count) if count else 0
        }
    except redis.RedisError:
        return {
            "prediction_count": None,
            "redis": "unavailable"
        }


@app.post("/predict")
def predict(data: PredictionInput):
    if len(data.features) != 30:
        raise HTTPException(
            status_code=400,
            detail="Exactly 30 features are required."
        )

    if not all(np.isfinite(value) for value in data.features):
        raise HTTPException(
            status_code=400,
            detail="All features must be finite numbers."
        )

    if redis_client is not None:
        try:
            redis_client.incr("prediction_count")
        except redis.RedisError:
            logger.warning("Redis unavailable; prediction continues")

    input_data = np.array([data.features])
    probability = float(model.predict_proba(input_data)[0][1])
    prediction = int(probability >= DECISION_THRESHOLD)

    logger.info("Prediction completed successfully")

    return {
        "prediction": prediction,
        "diagnosis": "Malignant" if prediction == 1 else "Benign",
        "malignant_probability": probability,
        "decision_threshold": DECISION_THRESHOLD
    }