"""Thin HTTP client used by every dashboard page (the dashboard never touches the DB directly)."""
from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")


class ApiError(Exception):
    pass


def _get(path: str, **params):
    try:
        r = requests.get(f"{API_URL}{path}", params={k: v for k, v in params.items() if v is not None}, timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        raise ApiError(f"{path}: {e}") from e


def health():
    return _get("/health")


def metrics():
    return _get("/metrics")


def volume(limit=5000):
    return _get("/metrics/volume", limit=limit)


def transactions(limit=200, search=None, risk_level=None, min_probability=None):
    return _get("/transactions", limit=limit, search=search or None, risk_level=risk_level or None,
                min_probability=min_probability)


def transaction(tx_id: str):
    return _get(f"/transactions/{tx_id}")


def alerts(limit=50, include_medium=False):
    return _get("/alerts", limit=limit, include_medium=str(include_medium).lower())


def explain(tx_id: str, top_k=12):
    return _get(f"/transactions/{tx_id}/explain", top_k=top_k)


@st.cache_data(ttl=30)
def model_performance():
    return _get("/model-performance")


@st.cache_data(ttl=30)
def model_info():
    return _get("/model-info")


RISK_COLORS = {"Low": "#2e9e6b", "Medium": "#e0a030", "High": "#d64545"}
