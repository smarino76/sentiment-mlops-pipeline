from datetime import datetime, timezone
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.responses import Response

from app.metrics import (
    leggi_metriche_csv,
    leggi_riepilogo_csv,
    leggi_ultimo_riepilogo_csv,
    registra_metrica,
)
from app.model import predici
from app.schemas import PredizioneOutput, TestoInput

app = FastAPI(title="Sentiment Analysis API")


def _registra_richiesta(
    request: Request,
    status_code: int,
    timestamp: datetime,
    inizio: float,
) -> None:
    if request.url.path != "/predict":
        return

    registra_metrica(
        endpoint=request.url.path,
        method=request.method,
        status_code=status_code,
        latency_ms=(perf_counter() - inizio) * 1000,
        inference_ms=getattr(request.state, "inference_ms", None),
        text_length=getattr(request.state, "text_length", None),
        word_count=getattr(request.state, "word_count", None),
        label=getattr(request.state, "label", None),
        score=getattr(request.state, "score", None),
        timestamp=timestamp,
    )


@app.middleware("http")
async def registra_metriche(request: Request, call_next):
    inizio = perf_counter()
    timestamp = datetime.now(timezone.utc)

    try:
        response = await call_next(request)
    except Exception:
        _registra_richiesta(request, 500, timestamp, inizio)
        raise

    _registra_richiesta(
        request, response.status_code, timestamp, inizio
    )
    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredizioneOutput)
def predict(dati: TestoInput, request: Request):
    request.state.text_length = len(dati.text)
    request.state.word_count = len(dati.text.split())
    inizio = perf_counter()
    risultato = predici(dati.text)
    request.state.inference_ms = (perf_counter() - inizio) * 1000
    request.state.label = risultato["label"]
    request.state.score = risultato["score"]
    return risultato


@app.get("/metrics.csv")
def metriche_csv():
    return Response(
        content=leggi_metriche_csv(), media_type="text/csv"
    )


@app.get("/metrics-summary.csv")
def riepilogo_metriche_csv():
    return Response(
        content=leggi_riepilogo_csv(), media_type="text/csv"
    )


@app.get("/metrics-latest.csv")
def ultimo_riepilogo_metriche_csv():
    return Response(
        content=leggi_ultimo_riepilogo_csv(), media_type="text/csv"
    )
