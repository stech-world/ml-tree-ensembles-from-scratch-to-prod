# 03 – Messa in produzione su AWS

Portare in produzione il modello della sezione 02 **come se fosse un task reale**. Valgono gli stessi requisiti comuni di [`linear-regression/03-production`](../../linear-regression/03-production/README.md) (Terraform, state remoto, bucket cifrati, SageMaker Pipelines, Model Registry, IAM least privilege, CloudWatch + SNS, budget, `terraform destroy` verificato). Qui ci sono solo le differenze.

## Cosa c'è di nuovo rispetto agli algoritmi precedenti

| Tema | Linear / logistic regression | Tree ensembles |
|---|---|---|
| Training | container prebuilt scikit-learn in script mode, con il nostro `train.py` | **algoritmo built-in XGBoost**: container di AWS, nessuno script, configurato solo con iperparametri e formato dei dati |
| Scelta degli iperparametri | in locale (CV nella sezione 02) | **Automatic Model Tuning** (ottimizzazione bayesiana) come step della pipeline (`TuningStep`) |
| Costo del training | istanze on-demand | **managed spot training** con checkpoint, e confronto dei costi |
| Modello servito | un container con preprocessing e modello insieme | **inference pipeline**: container scikit-learn (preprocessing) + container XGBoost in un unico modello registrato |
| Serving | real-time, batch | batch settimanale (pattern già visto, non è il focus) |

Restano come nei progetti precedenti e si riusano senza reinventarli: Step Functions + EventBridge + Athena per il batch (linear regression p2), quality gate (logistic regression), drift PSI fatto a mano (linear regression p1), MLflow gestito (facoltativo qui).

## Nota sui servizi AWS

Dal 30/07/2026 **SageMaker Model Monitor, Clarify, Debugger e Profiler non sono più aperti ai nuovi clienti** ([servizi in manutenzione](https://docs.aws.amazon.com/general/latest/gr/maintenance_services.html)). Quindi niente report di Debugger sul training XGBoost né spiegazioni con Clarify: monitoraggio e spiegazioni si fanno con codice proprio (`business.py`, `explain.py` della sezione 02, PSI della linear regression).

**Prima di iniziare**, verificare nella documentazione che siano ancora disponibili per nuovi clienti le funzionalità usate qui: algoritmo built-in XGBoost (e la sua versione più recente), Automatic Model Tuning, managed spot training, inference pipeline, batch transform, Pipelines, Model Registry.

## Quote del servizio

Su un account nuovo alcune quote di SageMaker valgono **0** o 1. Prima di iniziare controllare in **Service Quotas** (e chiedere l'aumento, che può richiedere giorni):
- `<tipo istanza> for spot training job usage` per l'istanza scelta (es. `ml.m5.large`);
- `<tipo istanza> for training job usage` (on-demand, per il confronto);
- numero di training job in parallelo per un tuning job;
- `<tipo istanza> for transform job usage`.

## Risorse condivise

Le risorse comuni stanno in `linear-regression/03-production/` (`bootstrap/`, `modules/`). **Questo è il terzo algoritmo che le usa**: come previsto dalle convenzioni della raccolta, è il momento di spostarle in una cartella comune alla radice (es. `machine-learning/aws-shared/`):
- spostare `bootstrap/` (insieme al suo state locale, `terraform.tfstate`) e `modules/`;
- aggiornare i percorsi dei moduli nei progetti della linear e della logistic regression;
- verificare con `terraform init` + `terraform plan` in ogni progetto già deployato che **non cambi nessuna risorsa** (spostare il sorgente di un modulo non cambia gli indirizzi delle risorse);
- aggiornare la sezione "Convenzioni" del README alla radice.

State di questo progetto nello stesso bucket, con chiave `trees-p1-bank-marketing/<env>/terraform.tfstate`. Il budget AWS è unico per l'account: verificare che la soglia basti anche per questo progetto (il tuning lancia molti job).

## Costi da tenere d'occhio
- **Tuning**: ogni tuning job lancia decine di training job; anche se il dataset è piccolo, ognuno paga l'avvio dell'istanza. Tenere basso il numero massimo di job in `dev`.
- **Batch transform**: si paga solo durante il job, ma con un'inference pipeline girano due container sulla stessa istanza.
- **MLflow** (se usato): il tracking server si paga per ora di accensione.
- Endpoint real-time: in questo progetto non servono; se se ne crea uno per un test, va cancellato subito.
- A fine esercizio: `terraform destroy` in `dev` e `prod`, e controllo che non restino training/tuning/transform job in esecuzione e checkpoint inutili su S3.

## Problemi

| Cartella | Pattern |
|---|---|
| [`p1-bank-marketing`](p1-bank-marketing/) | XGBoost built-in, tuning automatico su spot, inference pipeline in batch transform settimanale |
