import csv
import json
import os
import shutil
import subprocess
from datetime import datetime

import requests
from airflow import DAG
from airflow.operators.python import PythonOperator

DATA_DIR = "/opt/airflow/data"
EVALUATION_CSV = os.path.join(DATA_DIR, "evaluation.csv")
REPORT_PATH = os.path.join(DATA_DIR, "evaluation_report.json")
API_URL = os.getenv("SENTIMENT_API_URL", "http://api:8000")
ACCURACY_THRESHOLD = 0.80


def collect_data():
    with open(EVALUATION_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "text" not in rows[0] or "label" not in rows[0]:
        raise ValueError("Dataset di valutazione vuoto o senza colonne text/label")
    collected_dir = os.path.join(DATA_DIR, "collected")
    os.makedirs(collected_dir, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    snapshot = os.path.join(collected_dir, f"evaluation_{timestamp}.csv")
    shutil.copy(EVALUATION_CSV, snapshot)
    print(f"Raccolti {len(rows)} esempi etichettati in {snapshot}")


def evaluate_model():
    with open(EVALUATION_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    correct = 0
    details = []
    for row in rows:
        response = requests.post(
            f"{API_URL}/predict", json={"text": row["text"]}, timeout=60
        )
        response.raise_for_status()
        predicted = response.json()["label"]
        ok = predicted == row["label"]
        correct += int(ok)
        details.append(
            {"text": row["text"], "expected": row["label"],
             "predicted": predicted, "correct": ok}
        )
    accuracy = correct / len(rows)
    report = {
        "timestamp": datetime.utcnow().isoformat(),
        "examples": len(rows),
        "correct": correct,
        "accuracy": accuracy,
        "threshold": ACCURACY_THRESHOLD,
        "passed": accuracy >= ACCURACY_THRESHOLD,
        "details": details,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Accuracy: {accuracy:.2f} ({correct}/{len(rows)})")
    return accuracy


def relaunch_service():
    with open(REPORT_PATH, encoding="utf-8") as f:
        report = json.load(f)
    if not report["passed"]:
        print("Valutazione non superata: il servizio non viene rilanciato.")
        return
    result = subprocess.run(
        [
            "curl", "-s", "-X", "POST",
            "--unix-socket", "/var/run/docker.sock",
            "http://localhost/containers/sentiment-api/restart",
        ],
        capture_output=True, text=True, timeout=120,
    )
    print(f"Rilancio servizio: {result.stdout} {result.stderr}")


with DAG(
    dag_id="sentiment_evaluation",
    description="Raccolta dati, valutazione modello e rilancio servizio",
    start_date=datetime(2026, 12, 29),
    schedule="@daily",
    catchup=False,
) as dag:
    collect = PythonOperator(task_id="collect_data", python_callable=collect_data)
    evaluate = PythonOperator(task_id="evaluate_model", python_callable=evaluate_model)
    relaunch = PythonOperator(task_id="relaunch_service", python_callable=relaunch_service)

    collect >> evaluate >> relaunch
