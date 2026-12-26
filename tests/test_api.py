from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    risposta = client.get("/health")
    assert risposta.status_code == 200
    assert risposta.json() == {"status": "ok"}


def test_predict_positivo():
    risposta = client.post(
        "/predict", json={"text": "I love this product, it works great!"}
    )
    assert risposta.status_code == 200
    dati = risposta.json()
    assert dati["label"] == "positive"
    assert 0 <= dati["score"] <= 1


def test_predict_negativo():
    risposta = client.post(
        "/predict", json={"text": "This is the worst experience ever."}
    )
    assert risposta.status_code == 200
    assert risposta.json()["label"] == "negative"


def test_predict_input_non_valido():
    risposta = client.post("/predict", json={"text": 123})
    assert risposta.status_code == 422
