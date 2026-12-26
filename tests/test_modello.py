from app.model import predici


def test_modello_positivo():
    risultato = predici("I love this product, it works great!")
    assert risultato["label"] == "positive"
    assert risultato["score"] > 0.5


def test_modello_negativo():
    risultato = predici("This is the worst experience ever.")
    assert risultato["label"] == "negative"
    assert risultato["score"] > 0.5


def test_modello_neutro():
    risultato = predici("The meeting is scheduled for tomorrow at 10.")
    assert risultato["label"] == "neutral"
    assert risultato["score"] > 0.5
