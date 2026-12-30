from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.connection import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Transaction(Base):
    __tablename__ = "transactions"

    transaction_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    transaction_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    amount: Mapped[float] = mapped_column(Float)
    features: Mapped[dict] = mapped_column(JSON)       # the exact inputs the model received (no label!)

    prediction: Mapped["Prediction"] = relationship(back_populates="transaction", uselist=False)


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (Index("ix_predictions_risk_created", "risk_level", "created_at"),)

    prediction_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(ForeignKey("transactions.transaction_id"), unique=True, index=True)
    fraud_probability: Mapped[float] = mapped_column(Float, index=True)
    prediction: Mapped[str] = mapped_column(String(16))        # Fraud / Legitimate
    risk_level: Mapped[str] = mapped_column(String(8))         # Low / Medium / High
    model_version: Mapped[str] = mapped_column(String(32))
    latency_ms: Mapped[float] = mapped_column(Float)           # model inference only
    e2e_latency_ms: Mapped[float] = mapped_column(Float)       # handler start -> DB commit
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)

    transaction: Mapped[Transaction] = relationship(back_populates="prediction")


class GroundTruth(Base):
    """Simulation-only: the hidden dataset label, stored AFTER prediction so live performance can be scored.
    A real bank would receive this later as chargebacks / analyst decisions."""
    __tablename__ = "ground_truth"

    transaction_id: Mapped[str] = mapped_column(ForeignKey("transactions.transaction_id"), primary_key=True)
    label: Mapped[int] = mapped_column(Integer)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
