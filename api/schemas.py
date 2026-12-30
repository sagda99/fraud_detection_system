from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.config import V_FEATURES

# Input schema: Time, V1..V28, Amount. `extra="forbid"` means a request that includes "Class" (the label)
# is REJECTED with 422 -> the answer can never be sent to the model by accident.
_fields = {f: (float, Field(...)) for f in V_FEATURES}

TransactionBase = create_model(
    "TransactionBase",
    __config__=ConfigDict(extra="forbid"),
    transaction_id=(Optional[str], Field(None, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")),
    Time=(float, Field(..., ge=0, description="Seconds elapsed since the first transaction")),
    Amount=(float, Field(..., ge=0, le=1_000_000)),
    **_fields,
)


class TransactionIn(TransactionBase):  # type: ignore[misc, valid-type]
    pass


class PredictionOut(BaseModel):
    transaction_id: str
    fraud_probability: float
    prediction: Literal["Fraud", "Legitimate"]
    risk_level: Literal["Low", "Medium", "High"]
    model_version: str
    latency_ms: float
    e2e_latency_ms: float


class PredictionRow(PredictionOut):
    amount: float
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class TransactionDetail(PredictionRow):
    features: dict
    ground_truth: Optional[int] = None


class LabelIn(BaseModel):
    transaction_id: str
    label: Literal[0, 1]


class HealthOut(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None
    database: bool
