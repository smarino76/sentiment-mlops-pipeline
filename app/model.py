import os

from transformers import pipeline

# Il nome del modello è configurabile tramite variabile d'ambiente,
# per rendere flessibile il caricamento senza modificare il codice.
MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "cardiffnlp/twitter-roberta-base-sentiment-latest",
)

classificatore = pipeline(
    "sentiment-analysis",
    model=MODEL_NAME,
)


def predici(testo: str) -> dict:
    risultato = classificatore(testo)[0]
    return {"label": risultato["label"], "score": risultato["score"]}
