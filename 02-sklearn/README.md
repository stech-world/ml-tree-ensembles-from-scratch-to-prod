# 02 – Tree Ensembles con scikit-learn e XGBoost

Da qui in poi si usano `sklearn` e `xgboost` (la sezione 01 era solo didattica). Per ora c'è un solo problema; questo file contiene i requisiti comuni, validi anche per eventuali problemi futuri.

## Requisiti comuni

**Dati**
- Download da UCI con `ucimlrepo` (`fetch_ucirepo(id=...)`), con copia locale in `data/raw/` in formato Parquet, per non riscaricare ogni volta.
- Il dataset è piccolo (45k righe): niente `SAMPLE_SIZE`, si lavora sempre sul dataset completo.

**Codice**
- Caricamento e preparazione dei dati in `src/data.py`; preprocessing in `src/pipeline.py`; metriche di business (lift, guadagno cumulato, profitto nelle prime N chiamate) in `src/business.py`. Verranno riusati nella sezione 03.
- **Preprocessing e modello separati**: `pipeline.py` espone una funzione `build_preprocessor()` che restituisce un `ColumnTransformer` il cui output è una **matrice solo numerica** con un ordine delle colonne fisso e salvato. In produzione il preprocessing gira nel container scikit-learn e il modello nel container XGBoost di AWS, che accetta solo numeri (vedi sezione 03). Nei notebook si possono combinare in una `Pipeline` unica.
- Il codice in `src/` deve girare anche con **scikit-learn 1.4** (versione del container SageMaker, vedi linear regression): evitare API introdotte dopo. Attenzione in particolare ai parametri di `OneHotEncoder`, `TargetEncoder` e `HistGradientBoostingClassifier` (alcuni default e opzioni sono cambiati tra le versioni): controllare la documentazione della 1.4.
- Versione di `xgboost`: la stessa **major** del container built-in XGBoost di SageMaker più recente (controllare quale è prima di iniziare). Il modello allenato in cloud deve poter essere caricato e valutato in locale.
- Split train/validation/test **stratificato** 70/15/15, seed 42, fissato e documentato (salvo diversa decisione motivata in EDA, vedi README del problema). Il validation serve per early stopping e tuning; il test si guarda solo alla fine.

**Notebook**
- `01_eda.ipynb`: qualità dei dati, valori mancanti e categorie "unknown", sbilanciamento del target, tasso di conversione per ogni feature, **disponibilità di ogni feature al momento della decisione**, decisioni di pulizia motivate.
- `02_modeling.ipynb`:
  - baseline: selezione **casuale** dei clienti da chiamare e una **regola semplice di business** (vedi README del problema);
  - **logistica** con la stessa impostazione della sezione precedente (scaling, one-hot, `C` scelto con CV): è il modello lineare da battere;
  - **`DecisionTreeClassifier`**: albero profondo vs albero limitato (`max_depth`, `min_samples_leaf`) vs potatura cost-complexity (`ccp_alpha` scelto con CV, usando `cost_complexity_pruning_path`); visualizzare l'albero potato (`plot_tree`) e leggerlo come un insieme di regole;
  - **`RandomForestClassifier`**: effetto di `n_estimators`, `max_features`, `min_samples_leaf`; OOB score contro CV;
  - **`HistGradientBoostingClassifier`**: con early stopping interno; prova delle feature categoriche native (`categorical_features`) contro il one-hot;
  - **XGBoost** (`xgboost.XGBClassifier`) allenato sull'output di `build_preprocessor()`, esattamente come in produzione: early stopping sul validation, `scale_pos_weight` contro nessun peso. LightGBM facoltativo;
  - **tuning**: `RandomizedSearchCV` (o Optuna, facoltativo) sui parametri principali di XGBoost (profondità, learning rate, numero di alberi con early stopping, `subsample`, `colsample_bytree`, `min_child_weight`, regolarizzazione `lambda`/`alpha`). Registrare quante combinazioni servono prima che il miglioramento si fermi: servirà per dimensionare il tuning in cloud;
  - **curve di apprendimento** (`learning_curve`) del modello migliore: servirebbero più dati o un modello più complesso?
  - **vincoli di monotonia**: scegliere almeno una feature per cui il business si aspetta un effetto monotono, imporlo (`monotone_constraints` in XGBoost o `monotonic_cst` in HistGradientBoosting) e misurare quanto costa in metriche;
  - metriche: ROC-AUC, PR-AUC, log-loss e **metriche di business** (vedi README del problema) su test, più 5-fold CV stratificata sul train;
  - una tabella finale che confronta tutti i modelli: metriche, tempo di training, tempo di inferenza, dimensione del modello salvato.
- `03_explainability.ipynb`: spiegabilità del modello scelto (vedi README del problema).

**Output**
- `artifacts/preprocessor.joblib` (solo il `ColumnTransformer`) e `artifacts/model.json` (booster XGBoost nel formato nativo, non pickle: è portabile tra versioni ed è quello che si ritrova in produzione).
- `artifacts/feature_names.json`: ordine delle colonne in uscita dal preprocessor.
- `artifacts/metrics.json`: metriche statistiche e di business, iperparametri scelti, numero di alberi dopo early stopping, versione dei dati (hash del file), versioni di scikit-learn e xgboost.
- Il modello scelto deve battere entrambe le baseline e la logistica sulla **metrica di business** al test.

## Problemi

| Cartella | Problema |
|---|---|
| [`p1-bank-marketing`](p1-bank-marketing/) | Scelta dei clienti da chiamare in una campagna di telemarketing bancario |
