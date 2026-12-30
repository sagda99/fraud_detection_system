"""Offline evaluation helpers (kept separate from live operational monitoring)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def compute_metrics(y_true, proba, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y_true)),
        "n_fraud": int(y_true.sum()),
    }


def pr_curve_points(y_true, proba, max_points: int = 400) -> dict:
    p, r, t = precision_recall_curve(y_true, proba)
    idx = np.linspace(0, len(p) - 1, min(max_points, len(p))).astype(int)
    return {"precision": p[idx].round(5).tolist(), "recall": r[idx].round(5).tolist()}


def choose_thresholds(y_true, proba, target_recall: float = 0.90) -> dict:
    """Pick thresholds on VALIDATION data only.

    decision : maximises F1 -> a probability >= this is labelled "Fraud" (risk High).
    medium   : the highest threshold that still catches `target_recall` of fraud -> "Medium" review band.
    """
    p, r, t = precision_recall_curve(y_true, proba)
    p, r = p[:-1], r[:-1]                      # align with thresholds t
    f1 = np.where(p + r > 0, 2 * p * r / np.clip(p + r, 1e-12, None), 0)
    decision = float(t[int(np.argmax(f1))])
    ok = np.where(r >= target_recall)[0]
    medium = float(t[ok[-1]]) if len(ok) else decision / 2
    if medium >= decision:                     # keep the bands ordered and non-empty
        medium = decision / 2
    return {"decision": decision, "medium": medium, "target_recall": target_recall}
