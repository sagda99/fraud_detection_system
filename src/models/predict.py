"""Inference wrapper: loads the saved pipeline once and exposes prediction + SHAP explanations."""
from __future__ import annotations

import json
import time

import joblib
import pandas as pd
import shap

from src import config
from src.config import RAW_FEATURES


class FraudModel:
    def __init__(self, model_path=config.MODEL_PATH, meta_path=config.MODEL_META_PATH):
        self.pipeline = joblib.load(model_path)
        self.meta = json.loads(open(meta_path).read())
        self.version: str = self.meta["model_version"]
        self.thr_decision: float = self.meta["thresholds"]["decision"]
        self.thr_medium: float = self.meta["thresholds"]["medium"]
        self._clf = self.pipeline.named_steps["clf"]
        self._explainer = None  # built lazily; only tree models support TreeExplainer

    # ---- prediction -------------------------------------------------------------------------
    def predict_proba(self, features: dict | pd.DataFrame) -> tuple[float, float]:
        """Returns (fraud_probability, inference_latency_ms). Latency covers preprocessing + model only."""
        X = pd.DataFrame([features])[RAW_FEATURES] if isinstance(features, dict) else features[RAW_FEATURES]
        t0 = time.perf_counter()
        p = float(self.pipeline.predict_proba(X)[:, 1][0])
        return p, (time.perf_counter() - t0) * 1000

    # ---- business rules (separate from the model) ---------------------------------------------
    def classify(self, p: float) -> str:
        return "Fraud" if p >= self.thr_decision else "Legitimate"

    def risk_level(self, p: float) -> str:
        if p >= self.thr_decision:
            return "High"
        return "Medium" if p >= self.thr_medium else "Low"

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted preprocessing steps (feature engineering + scaling), skipping any sampler."""
        X = self.pipeline.named_steps["engineer"].transform(X)
        return self.pipeline.named_steps["scale"].transform(X)

    # ---- explainability ---------------------------------------------------------------------
    @property
    def explainer(self):
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self._clf)
        return self._explainer

    def explain(self, features: dict, top_k: int = 10) -> dict:
        X = self.transform(pd.DataFrame([features])[RAW_FEATURES])
        sv = self.explainer.shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        base = self.explainer.expected_value
        base = float(base[1] if hasattr(base, "__len__") else base)
        contribs = sorted(
            ({"feature": c, "value": float(X.iloc[0][c]), "shap_value": float(v)} for c, v in zip(X.columns, sv[0])),
            key=lambda d: abs(d["shap_value"]), reverse=True,
        )
        return {"base_value_logodds": base, "contributions": contribs[:top_k]}
