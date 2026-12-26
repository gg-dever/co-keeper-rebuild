import joblib
import pytest
from fastapi.testclient import TestClient

from cokeeper.api import MAX_BATCH, create_app
from cokeeper.calibrate import CalibratedModel
from cokeeper.integrations import QuickBooksSource, XeroSource
from cokeeper.models import FINAL_MODEL, MODELS
from cokeeper.schema import LABEL
from cokeeper.synth import DEFAULT_PATH
from cokeeper.train import RESULTS, train

ROW = {"vendor_name": "Tarnova Fuel", "memo": "diesel", "amount": -58.2}


@pytest.fixture(scope="module")
def client(tmp_path_factory, small):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    model = CalibratedModel(MODELS[FINAL_MODEL]).fit(small, small[LABEL])
    joblib.dump({"model": model, "info": {"model": FINAL_MODEL}}, path)
    with TestClient(create_app(path)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model": FINAL_MODEL}


def test_train_saves_the_final_model_without_the_final_year():
    bundle = train(DEFAULT_PATH, RESULTS)
    assert bundle["info"]["model"] == FINAL_MODEL
    assert bundle["info"]["trained_through"] == 2024
    assert bundle["model"].factory == MODELS[FINAL_MODEL]


def test_predict(client):
    r = client.post("/predict", json={"transactions": [ROW, {"memo": "rent", "amount": -2300}]})
    assert r.status_code == 200
    first, second = r.json()["predictions"]
    assert first["account"] == "6110 Van Fuel"
    assert 0 <= first["confidence"] <= 1 and first["tier"] in {"green", "yellow", "red"}
    assert len(first["alternatives"]) == 2 and first["account"] not in first["alternatives"]
    assert second["account"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"transactions": []},
        {"transactions": [ROW] * (MAX_BATCH + 1)},
        {"transactions": [{**ROW, "amount": 0}]},
        {"transactions": [{**ROW, "amount": "lots"}]},
        {"transactions": [{"vendor_name": "x"}]},
        {"transactions": [{"vendor_name": " ", "memo": "", "amount": 5}]},
        {"transactions": [{**ROW, "memo": "x" * 501}]},
        {"transactions": [{**ROW, "account": "6110 Van Fuel"}]},
    ],
)
def test_invalid_input_is_rejected(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_non_finite_amount_is_rejected(client):
    raw = '{"transactions": [{"memo": "x", "amount": 1e999}]}'
    r = client.post("/predict", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert "input" not in r.json()["detail"][0]


def test_missing_model_is_an_error_not_a_guess(tmp_path):
    with TestClient(create_app(tmp_path / "none.joblib")) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json={"transactions": [ROW]}).status_code == 503


def test_no_unexpected_routes(client):
    routes = {r.path for r in client.app.routes}
    assert routes == {
        "/health",
        "/predict",
        "/docs",
        "/docs/oauth2-redirect",
        "/redoc",
        "/openapi.json",
    }


@pytest.mark.parametrize("source", [QuickBooksSource, XeroSource])
def test_integration_stubs_always_refuse(source):
    with pytest.raises(NotImplementedError):
        source().fetch_transactions(None, None)
    with pytest.raises(NotImplementedError):
        source().write_account("1", "6110 Van Fuel")
