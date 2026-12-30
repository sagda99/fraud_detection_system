# Real-Time Fraud Detection System

An end-to-end ML engineering project: simulated card transactions stream into a **FastAPI** service, an
**XGBoost** model scores them, a separate **risk engine** assigns Low / Medium / High risk, results are persisted in
**PostgreSQL**, and a **Streamlit** dashboard shows live activity, per-transaction **SHAP** explanations and offline
model performance.

```
Transaction simulator ──HTTP──▶ FastAPI /predict ──▶ preprocessing → XGBoost → probability
  (holds back the label)             │                         │
                                     │                  risk engine (thresholds from validation)
                                     ▼                         ▼
                               PostgreSQL  ◀──── transactions + predictions (+ simulation labels)
                                     ▲
                        Streamlit dashboard (monitoring · transactions · investigation · model performance)
```

> **Scope.** The Kaggle data is anonymised (PCA features, 2 days, 492 frauds). This demonstrates real-time
> *inference* on historical data, not a production banking platform. A "High risk" result is an alert for human
> review, never proof of fraud.

## Quick start (local, no Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Data: download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud into data/raw/
#    (no account handy? `python scripts/make_synthetic_data.py` makes a stand-in; metrics on it are meaningless)

# 2. Train (writes models/best_model.joblib, models/model_meta.json, reports/metrics.json)
python -m src.models.train            # add --quick for a fast dry run

# 3. Run the stack (uses SQLite by default; set DATABASE_URL for Postgres)
uvicorn api.main:app --reload                                   # http://localhost:8000/docs
python -m simulator.transaction_generator --rate 5 --loop       # stream the held-out test split
streamlit run dashboard/app.py                                  # http://localhost:8501

pytest                                                          # automated tests
```

## Quick start (Docker)

```bash
cp .env.example .env
python -m src.models.train                       # artifacts are mounted into the API container
docker compose up --build                        # postgres + api + dashboard
docker compose --profile simulate up simulator   # start the transaction stream
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API, model and DB status |
| POST | `/predict` | Score a transaction (`Time`, `V1…V28`, `Amount`, optional `transaction_id`) |
| GET | `/transactions?search=&risk_level=` | Searchable history |
| GET | `/transactions/{id}` | One transaction with its features |
| GET | `/transactions/{id}/explain` | SHAP contributions for that transaction |
| GET | `/alerts` | High-risk transactions |
| GET | `/metrics` | **Live** operational stats (volume, latency, throughput, risk mix) |
| GET | `/model-performance` | **Offline** evaluation report from training |
| POST | `/labels` | Simulation only: record the hidden label *after* prediction |

```json
{"transaction_id": "TX1001", "fraud_probability": 0.94, "prediction": "Fraud",
 "risk_level": "High", "model_version": "1.0", "latency_ms": 3.1, "e2e_latency_ms": 6.4}
```

## Key engineering decisions

| Decision | Why |
|---|---|
| **Chronological 70/15/15 split** | Test data is always *later* than training data, like real deployment. Random splits overstate performance. |
| **Preprocessing inside one pipeline** | Scalers are fit on train only → no leakage; the exact same transform runs at training and serving time. |
| **`Time` → hour sin/cos; `Amount` → log1p + RobustScaler** | Raw `Time` only encodes "when in this dataset"; `Amount` is extremely skewed. |
| **Imbalance: class weights vs SMOTE, both compared** | SMOTE sits inside the pipeline so only training data is resampled. |
| **Model selection by validation PR-AUC** | Accuracy is meaningless at ~0.17 % fraud. |
| **Threshold chosen on validation (max F1); Medium band = ≥90 % recall point** | Test set is touched once, after the model and thresholds are frozen. |
| **Model ≠ business rules** | The model outputs a probability; `FraudModel.risk_level()` applies the bands. Change policy without retraining. |
| **Label can't reach the model** | `/predict` uses `extra="forbid"`: a request containing `Class` is rejected with 422. The simulator reports labels separately, after the prediction is stored. |
| **Two latencies** | `latency_ms` = preprocessing + model only. `e2e_latency_ms` = handler start → DB commit (excludes network and request parsing; the simulator logs full round-trip). |
| **Deployed model is the best *XGBoost* variant** | All families are compared and reported; the serving stack (TreeExplainer SHAP) is built for trees. If a baseline wins on validation it is logged in `reports/metrics.json` (`best_overall_on_validation`). |
| **Artifacts not committed by default** | `models/*.joblib` is git-ignored; remove that line in `.gitignore` if you want to version the model. |

## Repository layout

```
src/          config, preprocessing, train / evaluate / predict
api/          FastAPI app, schemas, routes
database/     SQLAlchemy connection, models, repository (all SQL)
simulator/    transaction_generator.py
dashboard/    Streamlit app + four pages
notebooks/    01 EDA · 02 preprocessing · 03 training · 04 evaluation · 05 SHAP
tests/        model, API and database tests
```

## Results

Fill this in after training on the real dataset (copy from `reports/metrics.json` / the dashboard):

| Split | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Validation | | | | |
| Test | | | | |

Decision threshold: _…_ · Why: _…_ · Known limitations: see notebook 05 and the scope note above.

## Roadmap (optional extensions)
Kafka between simulator and API · Redis cache · drift monitoring (PSI on feature distributions) · model registry /
versioned artifacts · LLM investigation assistant.
