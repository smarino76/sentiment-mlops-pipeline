from csv import DictReader
from datetime import datetime, timezone
from io import StringIO

from app import metrics


def test_registra_e_riepiloga_metriche(tmp_path, monkeypatch):
    monkeypatch.setattr(
        metrics, "PERCORSO_CSV", tmp_path / "metrics.csv"
    )
    timestamp = datetime(2026, 12, 26, 22, 14, tzinfo=timezone.utc)

    metrics.registra_metrica(
        endpoint="/predict",
        method="POST",
        status_code=200,
        latency_ms=120.5,
        inference_ms=100.2,
        text_length=28,
        word_count=5,
        label="positive",
        score=0.988,
        timestamp=timestamp,
    )
    metrics.registra_metrica(
        endpoint="/predict",
        method="POST",
        status_code=422,
        latency_ms=3.1,
        timestamp=timestamp,
    )

    righe = list(DictReader(StringIO(metrics.leggi_metriche_csv())))
    assert len(righe) == 2
    assert righe[0]["label"] == "positive"
    assert righe[1]["error"] == "1"

    riepilogo = list(
        DictReader(StringIO(metrics.leggi_riepilogo_csv()))
    )
    assert len(riepilogo) == 1
    assert riepilogo[0]["requests"] == "2"
    assert riepilogo[0]["errors"] == "1"
    assert riepilogo[0]["error_rate"] == "0.5"
    assert riepilogo[0]["sentiment_index"] == "1.0"


def test_riepilogo_senza_metriche(tmp_path, monkeypatch):
    monkeypatch.setattr(
        metrics, "PERCORSO_CSV", tmp_path / "metrics.csv"
    )

    riepilogo = list(
        DictReader(StringIO(metrics.leggi_riepilogo_csv()))
    )

    assert riepilogo == []
