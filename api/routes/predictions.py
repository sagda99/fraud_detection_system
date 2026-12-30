from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from api.dependencies import get_db, get_model
from api.schemas import PredictionOut, TransactionIn
from database import repository
from src.config import RAW_FEATURES

router = APIRouter(tags=["predictions"])
log = logging.getLogger("api.predict")


@router.post("/predict", response_model=PredictionOut)
def predict(tx: TransactionIn, db: Session = Depends(get_db), model=Depends(get_model)):
    t_start = time.perf_counter()
    payload = tx.model_dump()
    tx_id = payload.pop("transaction_id", None) or f"TX{uuid.uuid4().hex[:12].upper()}"
    features = {k: payload[k] for k in RAW_FEATURES}

    try:
        proba, infer_ms = model.predict_proba(features)
    except Exception:
        log.exception("inference failed for %s", tx_id)
        raise HTTPException(500, "Inference failed")

    label, risk = model.classify(proba), model.risk_level(proba)
    try:
        repository.save_transaction_with_prediction(
            db, transaction_id=tx_id, amount=features["Amount"], features=features, fraud_probability=proba,
            prediction=label, risk_level=risk, model_version=model.version, latency_ms=infer_ms,
            e2e_latency_ms=(time.perf_counter() - t_start) * 1000)
    except repository.DuplicateTransaction:
        raise HTTPException(409, f"Transaction {tx_id} already processed")
    e2e_ms = (time.perf_counter() - t_start) * 1000
    if risk == "High":
        log.warning("HIGH RISK %s p=%.3f amount=%.2f", tx_id, proba, features["Amount"])
    return PredictionOut(transaction_id=tx_id, fraud_probability=round(proba, 6), prediction=label,
                         risk_level=risk, model_version=model.version, latency_ms=round(infer_ms, 3),
                         e2e_latency_ms=round(e2e_ms, 3))
