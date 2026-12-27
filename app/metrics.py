"""Registrazione e lettura delle metriche del servizio."""

import csv
import io
import os
import threading
from collections import defaultdict
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from statistics import mean

COLONNE = [
    "timestamp",
    "endpoint",
    "method",
    "status_code",
    "latency_ms",
    "inference_ms",
    "text_length",
    "word_count",
    "label",
    "score",
    "error",
]

COLONNE_RIEPILOGO = [
    "timestamp",
    "requests",
    "errors",
    "error_rate",
    "avg_latency_ms",
    "p95_latency_ms",
    "avg_inference_ms",
    "positive",
    "neutral",
    "negative",
    "avg_score",
    "low_confidence_rate",
    "sentiment_index",
]

PERCORSO_CSV = Path(os.getenv("METRICS_CSV_PATH", "data/metrics.csv"))
_lock = threading.Lock()


def registra_metrica(
    *,
    endpoint: str,
    method: str,
    status_code: int,
    latency_ms: float,
    inference_ms: float | None = None,
    text_length: int | None = None,
    word_count: int | None = None,
    label: str | None = None,
    score: float | None = None,
    timestamp: datetime | None = None,
) -> None:
    """Aggiunge una riga con le metriche di una richiesta."""
    riga = {
        "timestamp": (timestamp or datetime.now(timezone.utc)).isoformat(),
        "endpoint": endpoint,
        "method": method,
        "status_code": status_code,
        "latency_ms": round(latency_ms, 3),
        "inference_ms": (
            round(inference_ms, 3) if inference_ms is not None else ""
        ),
        "text_length": text_length if text_length is not None else "",
        "word_count": word_count if word_count is not None else "",
        "label": label or "",
        "score": round(score, 6) if score is not None else "",
        "error": 1 if status_code >= 400 else 0,
    }

    with _lock:
        PERCORSO_CSV.parent.mkdir(parents=True, exist_ok=True)
        nuovo_file = (
            not PERCORSO_CSV.exists() or PERCORSO_CSV.stat().st_size == 0
        )

        with PERCORSO_CSV.open(
            "a", newline="", encoding="utf-8"
        ) as file_csv:
            writer = csv.DictWriter(file_csv, fieldnames=COLONNE)
            if nuovo_file:
                writer.writeheader()
            writer.writerow(riga)


def _leggi_righe() -> list[dict[str, str]]:
    with _lock:
        if not PERCORSO_CSV.exists():
            return []

        with PERCORSO_CSV.open(
            newline="", encoding="utf-8"
        ) as file_csv:
            return list(csv.DictReader(file_csv))


def leggi_metriche_csv() -> str:
    """Restituisce tutte le metriche grezze in formato CSV."""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=COLONNE)
    writer.writeheader()
    writer.writerows(_leggi_righe())
    return output.getvalue()


def _percentile(valori: list[float], percentile: int) -> float | str:
    if not valori:
        return ""

    ordinati = sorted(valori)
    indice = max(ceil(percentile / 100 * len(ordinati)) - 1, 0)
    return round(ordinati[indice], 3)


def leggi_riepilogo_csv() -> str:
    """Restituisce le metriche aggregate per minuto in formato CSV."""
    gruppi: dict[str, list[dict[str, str]]] = defaultdict(list)

    for riga in _leggi_righe():
        timestamp = datetime.fromisoformat(riga["timestamp"])
        minuto = timestamp.replace(second=0, microsecond=0).isoformat()
        gruppi[minuto].append(riga)

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=COLONNE_RIEPILOGO)
    writer.writeheader()

    for minuto in sorted(gruppi):
        eventi = gruppi[minuto]
        predizioni = [evento for evento in eventi if evento["label"]]
        latenze = [float(evento["latency_ms"]) for evento in eventi]
        inferenze = [
            float(evento["inference_ms"])
            for evento in eventi
            if evento["inference_ms"]
        ]
        score = [
            float(evento["score"]) for evento in predizioni if evento["score"]
        ]
        errori = sum(int(evento["error"]) for evento in eventi)
        positivi = sum(
            evento["label"] == "positive" for evento in predizioni
        )
        neutri = sum(evento["label"] == "neutral" for evento in predizioni)
        negativi = sum(
            evento["label"] == "negative" for evento in predizioni
        )

        writer.writerow(
            {
                "timestamp": minuto,
                "requests": len(eventi),
                "errors": errori,
                "error_rate": round(errori / len(eventi), 4),
                "avg_latency_ms": round(mean(latenze), 3),
                "p95_latency_ms": _percentile(latenze, 95),
                "avg_inference_ms": (
                    round(mean(inferenze), 3) if inferenze else ""
                ),
                "positive": positivi,
                "neutral": neutri,
                "negative": negativi,
                "avg_score": round(mean(score), 6) if score else "",
                "low_confidence_rate": (
                    round(
                        sum(valore < 0.60 for valore in score) / len(score),
                        4,
                    )
                    if score
                    else ""
                ),
                "sentiment_index": (
                    round((positivi - negativi) / len(predizioni), 4)
                    if predizioni
                    else ""
                ),
            }
        )

    return output.getvalue()


def leggi_ultimo_riepilogo_csv() -> str:
    """Restituisce solo l'ultimo minuto del riepilogo in formato CSV."""
    righe = leggi_riepilogo_csv().strip().splitlines()
    if len(righe) <= 1:
        return righe[0] + "\n" if righe else ""
    return righe[0] + "\n" + righe[-1] + "\n"
