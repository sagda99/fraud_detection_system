"""FastAPI application. Run: uvicorn api.main:app --reload"""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from api.routes import predictions, transactions
from api.schemas import HealthOut
from database import connection
from src import config

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.session_factory = getattr(app.state, "session_factory", connection.SessionLocal)
    connection.init_db(getattr(app.state, "engine", connection.engine))
    if getattr(app.state, "model", None) is None:
        try:
            from src.models.predict import FraudModel
            app.state.model = FraudModel()
            log.info("model %s loaded", app.state.model.version)
        except FileNotFoundError:
            app.state.model = None
            log.error("no trained model found at %s - /predict will return 503", config.MODEL_PATH)
    yield


app = FastAPI(title="Real-Time Fraud Detection API", version="1.0", lifespan=lifespan)
app.include_router(predictions.router)
app.include_router(transactions.router)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/health", response_model=HealthOut, tags=["system"])
def health(request: Request):
    db_ok = True
    try:
        with request.app.state.session_factory() as s:
            s.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
    m = request.app.state.model
    return HealthOut(status="ok" if (m is not None and db_ok) else "degraded", model_loaded=m is not None,
                     model_version=m.version if m else None, database=db_ok)


@app.get("/model-info", tags=["system"])
def model_info(request: Request):
    m = request.app.state.model
    if m is None:
        return JSONResponse(status_code=503, content={"detail": "Model not loaded"})
    return {**m.meta}


@app.get("/model-performance", tags=["system"])
def model_performance():
    """Offline evaluation report produced by training (kept separate from live /metrics)."""
    if not config.METRICS_PATH.exists():
        return JSONResponse(status_code=404, content={"detail": "No evaluation report. Run training first."})
    return json.loads(config.METRICS_PATH.read_text())
