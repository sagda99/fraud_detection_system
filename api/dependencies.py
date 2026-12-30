from __future__ import annotations

from fastapi import HTTPException, Request

from database.connection import SessionLocal


def get_db(request: Request):
    factory = getattr(request.app.state, "session_factory", SessionLocal)
    db = factory()
    try:
        yield db
    finally:
        db.close()


def get_model(request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(503, "Model not loaded. Train a model first (python -m src.models.train).")
    return model
