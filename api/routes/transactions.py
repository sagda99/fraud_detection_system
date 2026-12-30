from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from api.dependencies import get_db, get_model
from api.schemas import LabelIn, PredictionRow, TransactionDetail
from database import repository

router = APIRouter(tags=["transactions"])


def _row(p) -> dict:
    return {"transaction_id": p.transaction_id, "fraud_probability": p.fraud_probability,
            "prediction": p.prediction, "risk_level": p.risk_level, "model_version": p.model_version,
            "latency_ms": p.latency_ms, "e2e_latency_ms": p.e2e_latency_ms,
            "amount": p.transaction.amount, "created_at": p.created_at}


@router.get("/transactions", response_model=list[PredictionRow])
def list_transactions(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
                      search: Optional[str] = None, risk_level: Optional[list[str]] = Query(None),
                      min_probability: Optional[float] = Query(None, ge=0, le=1), db: Session = Depends(get_db)):
    return [_row(p) for p in repository.list_predictions(
        db, limit=limit, offset=offset, search=search, risk_levels=risk_level, min_probability=min_probability)]


@router.get("/transactions/{transaction_id}", response_model=TransactionDetail)
def get_transaction(transaction_id: str, db: Session = Depends(get_db)):
    tx = repository.get_transaction(db, transaction_id)
    if tx is None or tx.prediction is None:
        raise HTTPException(404, "Transaction not found")
    return {**_row(tx.prediction), "features": tx.features, "ground_truth": repository.get_label(db, transaction_id)}


@router.get("/transactions/{transaction_id}/explain")
def explain(transaction_id: str, top_k: int = Query(10, ge=1, le=40), db: Session = Depends(get_db),
            model=Depends(get_model)):
    tx = repository.get_transaction(db, transaction_id)
    if tx is None:
        raise HTTPException(404, "Transaction not found")
    return model.explain(tx.features, top_k=top_k)


@router.get("/alerts", response_model=list[PredictionRow])
def alerts(limit: int = Query(50, ge=1, le=500), include_medium: bool = False, db: Session = Depends(get_db)):
    levels = ("High", "Medium") if include_medium else ("High",)
    return [_row(p) for p in repository.suspicious(db, limit=limit, levels=levels)]


@router.get("/metrics")
def metrics(db: Session = Depends(get_db)):
    """Live operational statistics (not offline model evaluation)."""
    return {**repository.stats(db), "live_performance": repository.live_performance(db)}


@router.get("/metrics/volume")
def volume(limit: int = Query(5000, ge=1, le=20000), db: Session = Depends(get_db)):
    return repository.volume_over_time(db, limit)


@router.post("/labels", status_code=204)
def record_label(body: LabelIn, db: Session = Depends(get_db)):
    """SIMULATION ONLY. The simulator reports the hidden label *after* the prediction was made."""
    if not repository.set_label(db, body.transaction_id, body.label):
        raise HTTPException(404, "Transaction not found")
