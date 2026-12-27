# sentiment-mlops-pipeline
Pipeline MLOps di sentiment analysis con FastAPI, Docker, CI/CD, monitoraggio e Airflow

## Scelte tecniche

### PyTorch in versione CPU nell'immagine Docker

Il servizio di inferenza gira su CPU, quindi l'immagine Docker installa la variante CPU di PyTorch (`--index-url https://download.pytorch.org/whl/cpu`) invece della versione predefinita, che include le librerie CUDA per GPU. La variante CPU è molto più leggera: l'immagine si costruisce più in fretta, occupa meno spazio nel registry e si scarica più rapidamente in fase di deploy, senza alcuna perdita funzionale per un servizio che non usa la GPU.

