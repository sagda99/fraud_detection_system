import pytest

from database import repository as repo


def add(db, tid, p=0.9, pred="Fraud", risk="High", amount=10.0):
    return repo.save_transaction_with_prediction(
        db, transaction_id=tid, amount=amount, features={"Amount": amount}, fraud_probability=p,
        prediction=pred, risk_level=risk, model_version="t", latency_ms=1.0, e2e_latency_ms=2.0)


def test_insert_and_fetch(db):
    add(db, "A1")
    tx = repo.get_transaction(db, "A1")
    assert tx.amount == 10.0 and tx.prediction.risk_level == "High"
    assert repo.get_transaction(db, "nope") is None


def test_duplicate_rejected(db):
    add(db, "A1")
    with pytest.raises(repo.DuplicateTransaction):
        add(db, "A1")


def test_search_filter_and_suspicious(db):
    add(db, "AAA1")
    add(db, "BBB2", p=0.1, pred="Legitimate", risk="Low")
    assert [p.transaction_id for p in repo.list_predictions(db, search="bbb")] == ["BBB2"]
    assert [p.transaction_id for p in repo.suspicious(db)] == ["AAA1"]


def test_stats_and_live_performance(db):
    add(db, "T1"); add(db, "T2", pred="Legitimate", risk="Low", p=0.01); add(db, "T3", pred="Legitimate", risk="Low", p=0.02)
    s = repo.stats(db)
    assert s["total_transactions"] == 3 and s["fraud_detected"] == 1
    assert s["risk_distribution"] == {"Low": 2, "Medium": 0, "High": 1}
    repo.set_label(db, "T1", 1); repo.set_label(db, "T2", 0); repo.set_label(db, "T3", 1)
    perf = repo.live_performance(db)
    assert (perf["tp"], perf["tn"], perf["fn"], perf["fp"]) == (1, 1, 1, 0)
    assert perf["precision"] == 1.0 and perf["recall"] == 0.5
    assert repo.set_label(db, "missing", 1) is False
