from csv import DictReader
from io import StringIO

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_predict_registra_metrica():
    response = client.post(
        "/predict",
        json={"text": "I love this product, it works great!"},
    )
    assert response.status_code == 200

    metriche = client.get("/metrics.csv")
    assert metriche.status_code == 200
    assert metriche.headers["content-type"].startswith("text/csv")
    assert "positive" in metriche.text

    riepilogo = list(
        DictReader(
            StringIO(client.get("/metrics-summary.csv").text)
        )
    )
    assert len(riepilogo) == 1
    assert riepilogo[0]["requests"] == "1"
    assert riepilogo[0]["errors"] == "0"
    assert riepilogo[0]["positive"] == "1"


def test_predict_non_valido_registra_errore():
    response = client.post("/predict", json={})
    assert response.status_code == 422

    riepilogo = list(
        DictReader(
            StringIO(client.get("/metrics-summary.csv").text)
        )
    )
    assert len(riepilogo) == 1
    assert riepilogo[0]["requests"] == "1"
    assert riepilogo[0]["errors"] == "1"
    assert riepilogo[0]["error_rate"] == "1.0"
