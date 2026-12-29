# sentiment-mlops-pipeline
Pipeline MLOps di sentiment analysis con FastAPI, Docker, CI/CD, monitoraggio e Airflow

## Scelte tecniche

### PyTorch in versione CPU nell'immagine Docker

Il servizio di inferenza gira su CPU, quindi l'immagine Docker installa la variante CPU di PyTorch (`--index-url https://download.pytorch.org/whl/cpu`) invece della versione predefinita, che include le librerie CUDA per GPU. La variante CPU è molto più leggera: l'immagine si costruisce più in fretta, occupa meno spazio nel registry e si scarica più rapidamente in fase di deploy, senza alcuna perdita funzionale per un servizio che non usa la GPU.



## Orchestrazione con Airflow

Il DAG `sentiment_evaluation` in `dags/` esegue tre task in sequenza:

1. `collect_data`: legge il dataset etichettato `data/evaluation.csv` e ne salva una copia con timestamp in `data/collected/`.
2. `evaluate_model`: invia i testi all'endpoint `/predict`, confronta le predizioni con le etichette reali e scrive `data/evaluation_report.json` con l'accuracy.
3. `relaunch_service`: se l'accuracy supera la soglia di 0.80, riavvia il container del servizio; altrimenti non tocca nulla.

Il modello è pre-addestrato e non viene riaddestrato: la raccolta simula l'arrivo di nuovi dati etichettati, la valutazione verifica che il servizio si comporti come atteso e il rilancio simula il deploy della versione validata. In produzione, la raccolta si collegherebbe alla fonte reale dei dati e il rilancio metterebbe in produzione la nuova versione del modello.

Per avviare Airflow insieme al servizio: `docker compose up -d --build api` e poi `docker compose --profile airflow up -d airflow`. Interfaccia Airflow su `http://localhost:8080`.
