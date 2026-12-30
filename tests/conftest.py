import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.make_synthetic_data import make  # noqa: E402
from src import config  # noqa: E402


@pytest.fixture(scope="session")
def synth_df():
    return make(n=12000, fraud_rate=0.01, seed=1)


@pytest.fixture(scope="session")
def trained(tmp_path_factory, synth_df):
    """Train a tiny model into a temp dir (does not touch the real models/ folder)."""
    out = tmp_path_factory.mktemp("artifacts")
    csv = out / "creditcard.csv"
    synth_df.to_csv(csv, index=False)
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "MODELS_DIR", out)
    mp.setattr(config, "MODEL_PATH", out / "best_model.joblib")
    mp.setattr(config, "MODEL_META_PATH", out / "model_meta.json")
    mp.setattr(config, "REPORTS_DIR", out)
    mp.setattr(config, "METRICS_PATH", out / "metrics.json")
    from src.models import train
    metrics = train.main(quick=True, data_path=csv)
    mp.undo()
    return {"dir": out, "metrics": metrics}


@pytest.fixture(scope="session")
def fraud_model(trained):
    from src.models.predict import FraudModel
    return FraudModel(trained["dir"] / "best_model.joblib", trained["dir"] / "model_meta.json")


@pytest.fixture()
def db_engine():
    from database.connection import Base, create_db_engine
    from database import models  # noqa: F401
    eng = create_db_engine("sqlite://")
    Base.metadata.create_all(eng)
    return eng


@pytest.fixture()
def db(db_engine):
    s = sessionmaker(bind=db_engine, expire_on_commit=False)()
    yield s
    s.close()


@pytest.fixture()
def client(db_engine, fraud_model):
    from api.main import app
    app.state.engine = db_engine
    app.state.session_factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    app.state.model = fraud_model
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def fraud_payload(synth_df):
    row = synth_df[synth_df.Class == 1].iloc[0].drop("Class").to_dict()
    return row


@pytest.fixture()
def legit_payload(synth_df):
    return synth_df[synth_df.Class == 0].iloc[0].drop("Class").to_dict()
