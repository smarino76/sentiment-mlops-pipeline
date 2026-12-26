from transformers import pipeline

classificatore = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
)


def predici(testo: str) -> dict:
    risultato = classificatore(testo)[0]
    return {"label": risultato["label"], "score": risultato["score"]}
