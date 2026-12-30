import numpy as np

from src.config import RAW_FEATURES, TARGET
from src.data.preprocessing import build_preprocessor, split_chronological, split_xy
from src.models.evaluate import choose_thresholds, compute_metrics


def test_chronological_split_has_no_overlap_and_is_ordered(synth_df):
    tr, va, te = split_chronological(synth_df.sample(frac=1, random_state=0))
    assert len(tr) + len(va) + len(te) == len(synth_df)
    assert tr.Time.max() <= va.Time.min() and va.Time.max() <= te.Time.min()


def test_features_never_contain_label(synth_df):
    X, y = split_xy(synth_df)
    assert TARGET not in X.columns and list(X.columns) == RAW_FEATURES
    assert set(y.unique()) <= {0, 1}


def test_preprocessor_output_is_consistent(synth_df):
    X, _ = split_xy(synth_df)
    pre = build_preprocessor().fit(X.iloc[:5000])
    a, b = pre.transform(X.iloc[5000:5010]), pre.transform(X.iloc[5000:5010])
    assert list(a.columns) == list(b.columns) and "Time" not in a.columns and "Amount" not in a.columns
    assert not a.isna().any().any()


def test_thresholds_are_ordered_and_metrics_sane():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    p = np.clip(0.7 * y + rng.normal(0.2, 0.15, 2000), 0, 1)
    thr = choose_thresholds(y, p)
    assert 0 < thr["medium"] < thr["decision"] <= 1
    m = compute_metrics(y, p, thr["decision"])
    cm = m["confusion_matrix"]
    assert cm["tp"] + cm["fp"] + cm["fn"] + cm["tn"] == 2000


def test_training_artifacts_and_test_metrics(trained):
    m = trained["metrics"]
    assert (trained["dir"] / "best_model.joblib").exists()
    assert m["test"]["pr_auc"] > 0.5
    assert m["model_name"].startswith("xgb")


def test_predict_and_risk_levels(fraud_model, fraud_payload, legit_payload):
    p_f, lat = fraud_model.predict_proba(fraud_payload)
    p_l, _ = fraud_model.predict_proba(legit_payload)
    assert 0 <= p_l <= 1 and p_f > p_l and lat > 0
    assert fraud_model.risk_level(fraud_model.thr_decision) == "High"
    assert fraud_model.risk_level(0.0) == "Low"


def test_shap_explanation(fraud_model, fraud_payload):
    exp = fraud_model.explain(fraud_payload, top_k=5)
    assert len(exp["contributions"]) == 5
    assert {"feature", "value", "shap_value"} <= exp["contributions"][0].keys()
