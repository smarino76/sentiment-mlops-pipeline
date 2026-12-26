from fastapi import FastAPI

from app.model import predici
from app.schemas import PredizioneOutput, TestoInput

app = FastAPI(title="Sentiment Analysis API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredizioneOutput)
def predict(dati: TestoInput):
    return predici(dati.text)
