# P1 – Campagna di telemarketing bancario (produzione, batch con XGBoost built-in)

**Scenario**: ogni lunedì mattina il marketing carica su S3 la lista dei clienti candidabili per la campagna della settimana. Entro le 9 il call center deve avere la lista delle **N chiamate** da fare, ordinata per probabilità di sottoscrizione. Il modello viene riallenato una volta al mese con il tuning automatico degli iperparametri, spendendo il meno possibile.

## Requisiti

**Preparazione dei dati**
- Processing job (container scikit-learn 1.4) che scarica il dataset UCI, applica `data.py` della sezione 02 e scrive gli split su S3.
- Tenere da parte il 10% finale delle righe (il dataset è in ordine cronologico) come "clienti futuri" per la simulazione del batch, senza target nei file di input.
- Lo stesso step **allena il preprocessor** (`build_preprocessor()` della sezione 02) solo sul train, lo salva come artefatto di modello (`model.tar.gz` con `preprocessor.joblib`) e scrive train e validation nel **formato richiesto dall'algoritmo built-in**: CSV senza intestazione, **target nella prima colonna**, solo numeri, nessun ID. Il test si scrive con l'ID a parte, per la valutazione.
- Test locali (`tests/`) sul formato: numero e ordine delle colonne uguali a `feature_names.json`, nessun valore non numerico, target in prima colonna con valori 0/1.

**Training con XGBoost built-in**
- Immagine ottenuta con `sagemaker.image_uris.retrieve("xgboost", ...)`, versione fissata e uguale (come major) a quella di `xgboost` usata nella sezione 02.
- Nessuno script di training: il comportamento si configura con gli **iperparametri**, che vanno passati come **stringhe** (`objective`, `eval_metric`, `num_round`, `early_stopping_rounds`, `max_depth`, `eta`, ...), e con i canali `train` e `validation` di tipo `text/csv`.
- Punto di partenza degli iperparametri: quelli salvati in `metrics.json` della sezione 02.
- Nel README spiegare la differenza tra XGBoost **come algoritmo built-in** (usato qui) e XGBoost **come framework** in script mode (il nostro `train.py` dentro il container XGBoost): cosa si guadagna e cosa si perde con il primo.
- Verificare che il modello prodotto (`xgboost-model` dentro `model.tar.gz`) si carichi in locale con la versione di `xgboost` della sezione 02 e dia le stesse previsioni del container.

**Automatic Model Tuning**
- `HyperparameterTuner` sullo stesso estimator: metrica obiettivo `validation:auc` da massimizzare, strategia **bayesiana**, early stopping dei job poco promettenti (`early_stopping_type="Auto"`).
- Intervalli di ricerca (`ContinuousParameter`, `IntegerParameter`) scelti a partire dai risultati della sezione 02, con la scala giusta (logaritmica per `eta`, `lambda`, `alpha`).
- Budget come parametri della pipeline: numero massimo di job totali e paralleli (es. `dev`: 10 totali / 2 paralleli; `prod`: 30 / 3). Spiegare nel README perché con la strategia bayesiana troppi job in parallelo peggiorano la ricerca.
- Integrato nella SageMaker Pipeline come **`TuningStep`**; lo step successivo usa il modello migliore (`get_top_model_s3_uri`).
- Script `scripts/tuning_report.py`: tabella di tutti i job del tuning (iperparametri, AUC, durata, stato, fermato in anticipo sì/no) e grafico dell'AUC migliore al crescere del numero di job.

**Managed spot training**
- Tutti i training (anche quelli del tuning) su istanze **spot**: `use_spot_instances=True`, `max_run`, `max_wait` (≥ `max_run`) e `checkpoint_s3_uri` per job.
- **Ripresa dal checkpoint**: dimostrare che funziona. Ad esempio, lanciare un training con `num_round` alto, poi un secondo job con la stessa `checkpoint_s3_uri` che contiene già i checkpoint del primo, e mostrare dai log che riparte dall'ultimo round salvato invece che da zero. Documentare cosa succederebbe senza checkpoint in caso di interruzione.
- Script `scripts/training_costs.py`: per ogni job legge `TrainingTimeInSeconds` e `BillableTimeInSeconds`, calcola il costo con il prezzo orario dell'istanza (parametro, preso dalla pagina prezzi di SageMaker per la regione) e il risparmio rispetto all'on-demand.
- Lanciare almeno un training e un tuning (piccolo) anche **on-demand**, con la stessa configurazione, per il confronto.

**Valutazione e quality gate**
- Processing step che carica il modello migliore e il test preprocessato e calcola, con `business.py` della sezione 02: AUC, PR-AUC, conversioni, lift e profitto al 10% (e al 5% e 20%). Output in `evaluation.json`.
- Il modello si registra solo se: AUC ≥ soglia **e** profitto al 10% maggiore di quello della regola `poutcome = success` **e** non peggiore del modello approvato attualmente in produzione (se esiste).

**Inference pipeline**
- Un unico modello SageMaker (`PipelineModel`) con due container in sequenza:
  1. **scikit-learn** (prebuilt 1.4): `inference.py` con `input_fn`/`predict_fn`/`output_fn` che legge il CSV dei clienti (colonne dello schema di input), valida i valori, applica il preprocessor e restituisce un CSV solo numerico;
  2. **XGBoost** built-in: restituisce la probabilità di sottoscrizione.
- Definire e documentare il **contratto tra i due container** (content type in ingresso e in uscita di ciascuno; `SAGEMAKER_DEFAULT_INVOCATIONS_ACCEPT` dove serve).
- Registrato nel Model Registry come **un solo model package** con due container (approvazione manuale in `prod`): preprocessor e modello vengono sempre promossi insieme, con le stesse versioni.
- Test locali di `inference.py` (nessuna risorsa AWS): input valido, colonna mancante, categoria sconosciuta, valore fuori range.

**Batch settimanale**
- Simulazione: `scripts/upload_week.py` divide i "clienti futuri" in file settimanali e ne carica uno in `s3://<raw>/incoming/week=YYYY-WW/` (CSV con ID cliente e feature, senza target).
- Orchestrazione come nella linear regression p2: EventBridge Scheduler (lunedì mattina) → Step Functions → **Batch Transform** con l'ultimo model package approvato. Usare `input_filter`, `join_source="Input"` e `output_filter` per far passare l'ID del cliente accanto al punteggio senza mandarlo al modello.
- Step di classifica (Lambda o processing): ordina per punteggio e scrive le prime N righe (N = 10% della settimana, parametro) con `customer_id`, `score`, `rank` in Parquet su `s3://<processed>/call-lists/week=YYYY-WW/`.
- Tabella Glue + Athena; query di esempio salvate (es. composizione della lista per `job` ed età rispetto all'intera settimana).
- Idempotente: rieseguire la stessa settimana sovrascrive, non duplica.
- **Motivazioni (facoltativo)**: per le sole N chiamate, calcolare le 3 motivazioni principali con i valori SHAP nativi di XGBoost (`Booster.predict(..., pred_contribs=True)`, nessuna libreria in più) e i testi di `explain.py` della sezione 02.

**Retraining**
- SageMaker Pipeline completa (preprocess → tuning → evaluate → condizione → registrazione dell'inference pipeline), lanciata una volta al mese da EventBridge o a mano.

**Monitoraggio**
- **Drift** delle feature della settimana rispetto al train: riusare il PSI della linear regression p1, metriche su CloudWatch.
- **Ground truth**: `scripts/publish_outcomes.py` carica, una settimana dopo, l'esito reale delle chiamate fatte (solo per i clienti in lista). Un job calcola il tasso di conversione reale della lista e il lift rispetto al tasso medio della settimana, e li pubblica su CloudWatch con un allarme quando il lift scende sotto la soglia del quality gate. (Nella realtà l'esito dei clienti **non** chiamati non si conosce mai: spiegare che problema crea per i retraining futuri.)
- Allarmi su fallimento di Step Functions, del batch transform e della pipeline → SNS.

## Domande a cui rispondere (nel README finale)
- Quanto si è risparmiato con lo spot, sul singolo training e sul tuning? Ci sono state interruzioni? Con un dataset così piccolo, quanta parte del tempo fatturato è avvio del container invece che training vero?
- Il tuning in cloud trova un modello migliore di quello della sezione 02? Dopo quanti job il miglioramento si ferma? Il costo del tuning è giustificato dal guadagno sulla metrica di business?
- Il tuning ottimizza l'AUC, ma la banca guarda il profitto nelle prime N chiamate: le due metriche scelgono lo stesso modello? Che alternative ci sono (es. `validation:aucpr`, o una metrica calcolata da noi in uno script)?
- Inference pipeline contro un unico container con preprocessing e modello insieme (come nei progetti precedenti): vantaggi e svantaggi (latenza, versioni, manutenzione, possibilità di aggiornare uno dei due).

## Struttura (indicativa)
```
src/          inference.py (container scikit-learn), schema.py, ranking.py, monitoring.py
pipeline/     build_pipeline.py (definizioni SDK) + steps/ (preprocess, evaluate, drift, outcomes)
terraform/    infrastruttura del problema (bucket, ruoli, pipeline, Step Functions, scheduler, Glue/Athena, allarmi); envs/ = dev/prod
scripts/      avvio pipeline, gestione registry, report del tuning, costi spot/on-demand, simulazione settimane ed esiti
tests/        test locali (nessuna risorsa AWS)
```

A lavoro finito, come per i progetti precedenti: diagramma dell'architettura, comandi di deploy/test/destroy, stima dei costi, **tabella dei costi di training on-demand vs spot** (singolo job e tuning completo), tabella degli scostamenti dai requisiti con il motivo.
