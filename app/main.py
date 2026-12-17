"""Battery Safety Prediction API.

Run locally:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs for the interactive API page.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.model import BatteryModel
from app.schemas import (
    BatchRequest,
    BatchResponse,
    BatteryReading,
    HealthResponse,
    ModelInfo,
    Prediction,
    SafetyLevel,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("battery-api")

state: dict[str, BatteryModel | None] = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup, not on every request.
    state["model"] = None
    try:
        state["model"] = BatteryModel()
        logger.info("Model %s loaded", state["model"].version)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
    yield
    state["model"] = None


app = FastAPI(
    title="Battery Safety Prediction API",
    description="Classifies Li-ion cell telemetry as SAFE, WARNING or CRITICAL "
    "to give early warning of thermal runaway.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    logger.info("%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code, ms)
    return response


def get_model() -> BatteryModel:
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return model


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    model = state["model"]
    return HealthResponse(
        status="ok" if model else "degraded",
        model_loaded=model is not None,
        model_version=model.version if model else None,
    )


@app.get("/model/info", response_model=ModelInfo, tags=["system"])
def model_info() -> ModelInfo:
    model = get_model()
    return ModelInfo(
        model_version=model.version,
        selected_model=model.selected_model,
        features=model.features,
        labels=[SafetyLevel(v) for v in model.labels.values()],
        test_metrics=model.test_metrics,
    )


@app.post("/predict", response_model=Prediction, tags=["prediction"])
def predict(reading: BatteryReading) -> Prediction:
    result = get_model().predict([reading])[0]
    if result.safety_level is SafetyLevel.CRITICAL:
        logger.warning("CRITICAL reading: %s", reading.model_dump())
    return result


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(batch: BatchRequest) -> BatchResponse:
    results = get_model().predict(batch.readings)
    counts = Counter(r.safety_level for r in results)
    return BatchResponse(
        predictions=results,
        summary={level: counts.get(level, 0) for level in SafetyLevel},
    )
