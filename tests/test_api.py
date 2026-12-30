def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["model_loaded"] and r["database"]


def test_predict_returns_expected_shape(client, fraud_payload):
    r = client.post("/predict", json={**fraud_payload, "transaction_id": "TX1001"})
    assert r.status_code == 200
    body = r.json()
    assert body["transaction_id"] == "TX1001"
    assert body["prediction"] in {"Fraud", "Legitimate"} and body["risk_level"] in {"Low", "Medium", "High"}
    assert 0 <= body["fraud_probability"] <= 1 and body["latency_ms"] > 0


def test_label_field_is_rejected(client, fraud_payload):
    """Design rule A: the answer (Class) must never reach the model."""
    r = client.post("/predict", json={**fraud_payload, "Class": 1})
    assert r.status_code == 422


def test_invalid_requests(client, fraud_payload):
    bad = dict(fraud_payload); bad.pop("V5")
    assert client.post("/predict", json=bad).status_code == 422
    assert client.post("/predict", json={**fraud_payload, "Amount": -5}).status_code == 422
    assert client.post("/predict", json={**fraud_payload, "V1": "abc"}).status_code == 422


def test_duplicate_transaction_conflict(client, legit_payload):
    p = {**legit_payload, "transaction_id": "DUP1"}
    assert client.post("/predict", json=p).status_code == 200
    assert client.post("/predict", json=p).status_code == 409


def test_transactions_alerts_metrics_labels_explain(client, fraud_payload, legit_payload):
    client.post("/predict", json={**fraud_payload, "transaction_id": "F1"})
    client.post("/predict", json={**legit_payload, "transaction_id": "L1"})
    assert {t["transaction_id"] for t in client.get("/transactions").json()} == {"F1", "L1"}
    assert [t["transaction_id"] for t in client.get("/transactions", params={"search": "f1"}).json()] == ["F1"]
    detail = client.get("/transactions/F1").json()
    assert "V14" in detail["features"] and "Class" not in detail["features"]
    assert client.get("/transactions/nope").status_code == 404
    assert any(a["transaction_id"] == "F1" for a in client.get("/alerts").json())
    assert client.post("/labels", json={"transaction_id": "F1", "label": 1}).status_code == 204
    m = client.get("/metrics").json()
    assert m["total_transactions"] == 2 and m["live_performance"]["labelled"] == 1
    exp = client.get("/transactions/F1/explain", params={"top_k": 4}).json()
    assert len(exp["contributions"]) == 4
