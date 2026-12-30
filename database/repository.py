"""All SQL lives here, so API routes stay thin and the database is easy to test."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session, joinedload

from database.models import GroundTruth, Prediction, Transaction


class DuplicateTransaction(Exception):
    pass


def save_transaction_with_prediction(db: Session, *, transaction_id: str, amount: float, features: dict,
                                     fraud_probability: float, prediction: str, risk_level: str,
                                     model_version: str, latency_ms: float, e2e_latency_ms: float = 0.0,
                                     transaction_time: datetime | None = None) -> Prediction:
    if db.get(Transaction, transaction_id) is not None:
        raise DuplicateTransaction(transaction_id)
    tx = Transaction(transaction_id=transaction_id, amount=amount, features=features,
                     transaction_time=transaction_time or datetime.now(timezone.utc))
    pred = Prediction(transaction_id=transaction_id, fraud_probability=fraud_probability, prediction=prediction,
                      risk_level=risk_level, model_version=model_version, latency_ms=latency_ms,
                      e2e_latency_ms=e2e_latency_ms)
    db.add_all([tx, pred])
    db.commit()
    return pred


def get_transaction(db: Session, transaction_id: str) -> Transaction | None:
    return db.scalar(select(Transaction).options(joinedload(Transaction.prediction)).where(
        Transaction.transaction_id == transaction_id))


def list_predictions(db: Session, *, limit: int = 50, offset: int = 0, search: str | None = None,
                     risk_levels: list[str] | None = None, min_probability: float | None = None):
    q = (select(Prediction).options(joinedload(Prediction.transaction)).order_by(Prediction.prediction_id.desc()))
    if search:
        q = q.where(Prediction.transaction_id.ilike(f"%{search}%"))
    if risk_levels:
        q = q.where(Prediction.risk_level.in_(risk_levels))
    if min_probability is not None:
        q = q.where(Prediction.fraud_probability >= min_probability)
    return list(db.scalars(q.limit(limit).offset(offset)))


def suspicious(db: Session, *, limit: int = 50, levels=("High",)):
    return list_predictions(db, limit=limit, risk_levels=list(levels))


def set_label(db: Session, transaction_id: str, label: int) -> bool:
    if db.get(Transaction, transaction_id) is None:
        return False
    row = db.get(GroundTruth, transaction_id)
    if row:
        row.label = label
    else:
        db.add(GroundTruth(transaction_id=transaction_id, label=label))
    db.commit()
    return True


def get_label(db: Session, transaction_id: str) -> int | None:
    row = db.get(GroundTruth, transaction_id)
    return row.label if row else None


def stats(db: Session) -> dict:
    total, fraud, avg_lat, avg_e2e, p95 = 0, 0, 0.0, 0.0, 0.0
    total, fraud, avg_lat, avg_e2e = db.execute(select(
        func.count(Prediction.prediction_id),
        func.coalesce(func.sum(case((Prediction.prediction == "Fraud", 1), else_=0)), 0),
        func.coalesce(func.avg(Prediction.latency_ms), 0.0),
        func.coalesce(func.avg(Prediction.e2e_latency_ms), 0.0),
    )).one()
    lat = sorted(db.scalars(select(Prediction.e2e_latency_ms).order_by(Prediction.prediction_id.desc()).limit(1000)))
    if lat:
        p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
    dist = dict(db.execute(select(Prediction.risk_level, func.count()).group_by(Prediction.risk_level)).all())
    first, last = db.execute(select(func.min(Prediction.created_at), func.max(Prediction.created_at))).one()
    throughput = 0.0
    if first and last and total > 1:
        # sqlite returns naive datetimes; compare consistently
        span = (last - first).total_seconds()
        throughput = total / span if span > 0 else 0.0
    return {
        "total_transactions": int(total), "fraud_detected": int(fraud),
        "fraud_rate": (fraud / total) if total else 0.0,
        "avg_inference_latency_ms": float(avg_lat), "avg_e2e_latency_ms": float(avg_e2e),
        "p95_e2e_latency_ms": float(p95), "throughput_tps": float(throughput),
        "risk_distribution": {k: int(dist.get(k, 0)) for k in ("Low", "Medium", "High")},
    }


def volume_over_time(db: Session, limit: int = 5000) -> list[dict]:
    """Recent predictions bucketed per second/minute is done client-side; we return raw timestamps + risk."""
    rows = db.execute(select(Prediction.created_at, Prediction.risk_level, Prediction.prediction)
                      .order_by(Prediction.prediction_id.desc()).limit(limit)).all()
    return [{"created_at": r[0].isoformat(), "risk_level": r[1], "prediction": r[2]} for r in reversed(rows)]


def live_performance(db: Session) -> dict:
    """Compare live predictions with simulator-recorded labels (simulation only)."""
    rows = db.execute(select(Prediction.prediction, GroundTruth.label)
                      .join(GroundTruth, GroundTruth.transaction_id == Prediction.transaction_id)).all()
    tp = sum(1 for p, y in rows if p == "Fraud" and y == 1)
    fp = sum(1 for p, y in rows if p == "Fraud" and y == 0)
    fn = sum(1 for p, y in rows if p != "Fraud" and y == 1)
    tn = len(rows) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
    return {"labelled": len(rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1}
