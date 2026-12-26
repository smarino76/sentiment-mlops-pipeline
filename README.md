# sentiment-mlops-pipeline
Pipeline MLOps di sentiment analysis con FastAPI, Docker, CI/CD, monitoraggio e Airflow

## Scelte tecniche

### PyTorch in versione CPU nell'immagine Docker

Il servizio di inferenza gira su CPU, quindi l'immagine Docker installa la variante CPU di PyTorch (`--index-url https://download.pytorch.org/whl/cpu`) invece della versione predefinita, che include le librerie CUDA per GPU. La variante CPU è molto più leggera: l'immagine si costruisce più in fretta, occupa meno spazio nel registry e si scarica più rapidamente in fase di deploy, senza alcuna perdita funzionale per un servizio che non usa la GPU.

## Note di apprendimento

Questo progetto è stato anche un percorso di apprendimento autonomo.
Oltre ai contenuti del corso, ho approfondito alcuni concetti
consultando documentazione online, esempi di codice e utilizzando
strumenti di AI come supporto allo studio e al confronto delle
possibili soluzioni.

In particolare, durante lo sviluppo del monitoraggio ho imparato:

- a utilizzare un middleware HTTP di FastAPI per intercettare ogni
  richiesta prima dell'endpoint e la risposta al suo ritorno,
  misurando latenza e registrando anche gli errori di validazione;
- a utilizzare `io.StringIO` per costruire un CSV in memoria e
  restituirlo tramite HTTP senza creare un file temporaneo su disco;
- ad aggregare le metriche per minuto per ottenere indicatori come
  tasso di errore, latenza media e p95, distribuzione del sentiment
  e indice di sentiment.

Le scelte adottate sono state verificate eseguendo il servizio,
i test automatici con pytest e il controllo di qualità con flake8.
