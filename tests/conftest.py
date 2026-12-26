import pytest

from app import metrics


@pytest.fixture(autouse=True)
def percorso_metriche_temporaneo(tmp_path, monkeypatch):
    monkeypatch.setattr(
        metrics, "PERCORSO_CSV", tmp_path / "metrics.csv"
    )
