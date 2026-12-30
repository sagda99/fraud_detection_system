"""Train, compare and persist the fraud model.

    python -m src.models.train            # full run
    python -m src.models.train --quick    # tiny search, for smoke tests / CI

Selection uses VALIDATION PR-AUC (accuracy is meaningless at 0.17% fraud). The test split is only
touched once, at the very end, with the already-frozen model and threshold.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import random
import time
from datetime import datetime, timezone

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from src import config
from src.data.preprocessing import preprocessing_steps, load_raw, split_chronological, split_xy
from src.models.evaluate import choose_thresholds, compute_metrics, pr_curve_points

log = logging.getLogger("train")


def make_pipeline(clf, smote: bool = False):
    steps = preprocessing_steps()
    if smote:
        steps.append(("smote", SMOTE(random_state=config.RANDOM_STATE)))   # applied to TRAIN folds only
    steps.append(("clf", clf))
    return ImbPipeline(steps)


def xgb(spw: float, **kw):
    params = dict(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                  scale_pos_weight=spw, eval_metric="aucpr", tree_method="hist", n_jobs=-1,
                  random_state=config.RANDOM_STATE)
    params.update(kw)
    return XGBClassifier(**params)


def fit_eval(name, pipe, Xtr, ytr, Xva, yva, results, store):
    t0 = time.time()
    pipe.fit(Xtr, ytr)
    pr_auc = average_precision_score(yva, pipe.predict_proba(Xva)[:, 1])
    results.append({"model": name, "val_pr_auc": float(pr_auc), "fit_seconds": round(time.time() - t0, 1)})
    store[name] = pipe
    log.info("%-28s val PR-AUC=%.4f", name, pr_auc)
    return pr_auc


def main(quick: bool = False, data_path=config.RAW_DATA_PATH):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = load_raw(data_path)
    train, val, test = split_chronological(df)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split_xy(train), split_xy(val), split_xy(test)
    log.info("split sizes train/val/test = %d/%d/%d | fraud = %d/%d/%d", len(train), len(val), len(test),
             ytr.sum(), yva.sum(), yte.sum())
    spw = float((ytr == 0).sum() / max(ytr.sum(), 1))

    results, models = [], {}
    n_est = 60 if quick else 200

    # 1) Baselines (class weights handle the imbalance)
    fit_eval("logreg_balanced", make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced")),
             Xtr, ytr, Xva, yva, results, models)
    fit_eval("random_forest_balanced", make_pipeline(RandomForestClassifier(
        n_estimators=n_est, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1,
        random_state=config.RANDOM_STATE)), Xtr, ytr, Xva, yva, results, models)
    fit_eval("xgboost_weighted", make_pipeline(xgb(spw, n_estimators=100 if quick else 300)),
             Xtr, ytr, Xva, yva, results, models)

    # 2) SMOTE experiment (oversampling inside the pipeline => only the training data is resampled)
    if ytr.sum() > 6:
        fit_eval("xgboost_smote", make_pipeline(xgb(1.0, n_estimators=100 if quick else 300), smote=True),
                 Xtr, ytr, Xva, yva, results, models)

    # 3) Small randomised hyper-parameter search for XGBoost, scored on the validation split
    grid = list(itertools.product([3, 5, 7], [0.05, 0.1], [1, 5], [0.7, 0.9]))
    random.Random(config.RANDOM_STATE).shuffle(grid)
    for depth, lr, mcw, cs in grid[: 3 if quick else 12]:
        name = f"xgb_d{depth}_lr{lr}_mcw{mcw}_cs{cs}"
        fit_eval(name, make_pipeline(xgb(spw, max_depth=depth, learning_rate=lr, min_child_weight=mcw,
                                         colsample_bytree=cs, n_estimators=100 if quick else 300)),
                 Xtr, ytr, Xva, yva, results, models)

    # All families are compared and reported. The *deployed* model is the best XGBoost variant, because the
    # serving stack (TreeExplainer SHAP, low-latency inference) is built around it. If a baseline wins on
    # validation PR-AUC, that is logged and recorded in the metrics report rather than hidden.
    overall = max(results, key=lambda r: r["val_pr_auc"])["model"]
    best_name = max((r for r in results if r["model"].startswith("xgb")), key=lambda r: r["val_pr_auc"])["model"]
    if overall != best_name:
        log.warning("%s beat the best XGBoost variant (%s) on validation; deploying XGBoost by design.",
                    overall, best_name)
    best = models[best_name]
    log.info("selected model: %s", best_name)

    # 4) Threshold from validation only
    val_proba = best.predict_proba(Xva)[:, 1]
    thr = choose_thresholds(yva, val_proba)
    log.info("thresholds: %s", thr)

    # 5) One-shot evaluation on the untouched test split
    test_proba = best.predict_proba(Xte)[:, 1]
    metrics = {
        "model_name": best_name,
        "best_overall_on_validation": overall,
        "model_version": config.MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "split": {"train": len(train), "val": len(val), "test": len(test),
                  "fraud": {"train": int(ytr.sum()), "val": int(yva.sum()), "test": int(yte.sum())}},
        "thresholds": thr,
        "candidates": sorted(results, key=lambda r: -r["val_pr_auc"]),
        "validation": compute_metrics(yva, val_proba, thr["decision"]),
        "test": compute_metrics(yte, test_proba, thr["decision"]),
        "test_pr_curve": pr_curve_points(yte, test_proba),
    }

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, config.MODEL_PATH)
    meta = {"model_name": best_name, "model_version": config.MODEL_VERSION, "thresholds": thr,
            "trained_at": metrics["trained_at"], "features": list(Xtr.columns)}
    config.MODEL_META_PATH.write_text(json.dumps(meta, indent=2))
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    log.info("TEST  %s", {k: round(v, 4) for k, v in metrics["test"].items() if isinstance(v, float)})
    log.info("saved %s, %s, %s", config.MODEL_PATH, config.MODEL_META_PATH, config.METRICS_PATH)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data", default=str(config.RAW_DATA_PATH))
    a = ap.parse_args()
    from pathlib import Path
    main(a.quick, Path(a.data))
