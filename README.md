# Tree Ensembles

Terzo algoritmo della raccolta, dopo [`logistic-regression`](../logistic-regression/). Si passa dai modelli **lineari** ai modelli ad **albero**: un singolo albero di decisione, poi le due famiglie di ensemble che dominano i dati tabellari, **random forest** (bagging) e **gradient boosting**.

## Perché gli alberi dopo la logistica

- La logistica vede ogni feature come una retta (`coef × valore`): non coglie da sola relazioni a U, effetti soglia e interazioni tra feature, a meno di costruirle a mano. Nel progetto sull'insolvenza la cella "Limiti del modello logistico" ne ha già mostrati alcuni. Un albero li impara da solo, dividendo lo spazio in rettangoli.
- Concetti nuovi:
  - **impurità** (Gini, entropia, MSE) e ricerca **greedy** dello split migliore;
  - **overfitting** di un albero profondo, potatura, compromesso **bias/varianza**;
  - **bagging** (bootstrap + media) e **sottocampionamento delle feature**: perché una media di alberi instabili è stabile;
  - **boosting** come **discesa del gradiente nello spazio delle funzioni**: ogni albero corregge il gradiente della loss dei precedenti (lo stesso gradiente della lineare e della logistica, ma applicato alle previsioni invece che ai pesi);
  - **early stopping**, learning rate e numero di alberi;
  - **importanza delle feature** (per riduzione di impurità vs per permutazione), **SHAP** per alberi, **vincoli di monotonia**.
- Gli alberi non hanno bisogno di scaling e gestiscono bene feature miste: cambia il preprocessing rispetto ai modelli lineari.
- Gradient boosting (XGBoost, LightGBM) resta lo stato dell'arte sui dati tabellari anche nell'era del deep learning: è il modello da battere prima di provare una rete neurale.

## Struttura

```
tree-ensembles/
├── 01-from-scratch/          # albero CART, random forest e gradient boosting a mano + esercizio su Wine Quality
├── 02-sklearn/
│   └── p1-bank-marketing/    # studio in notebook del problema
└── 03-production/
    └── p1-bank-marketing/    # lista settimanale dei clienti da chiamare, con XGBoost built-in su AWS
```

## Il problema

| | P1 – Campagna di telemarketing bancario |
|---|---|
| Dataset | [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (UCI id `222`, banca portoghese, 2008–2010) |
| Righe | 45.211 contatti |
| Feature | 16 miste (anagrafica, situazione finanziaria, dati del contatto della campagna attuale e di quella precedente) |
| Target | il cliente sottoscrive un deposito a termine (sì/no, circa 12% positivi) |
| Caso d'uso | la banca ha un budget di **N chiamate** per campagna: scegliere **chi chiamare** per massimizzare le sottoscrizioni |
| Produzione | **batch settimanale** con l'algoritmo built-in XGBoost di SageMaker, tuning automatico degli iperparametri, training su istanze spot, inference pipeline (preprocessing + modello) |

**Perché questo dataset**: dati tabellari reali con feature numeriche e categoriche, valori mancanti, classi sbilanciate e una metrica di business naturale (conversioni nelle prime N chiamate). Contiene anche una **trappola classica** dei dati tabellari, da scoprire durante l'EDA (vedi il README del problema).

## Ordine consigliato

1. `01-from-scratch` → impurità, split, bagging e boosting implementati a mano.
2. `02-sklearn/p1-bank-marketing` → EDA, controllo di cosa è disponibile al momento della decisione, dal singolo albero a XGBoost, tuning, spiegabilità, metrica di business.
3. `03-production/p1-bank-marketing` → stesso modello con XGBoost built-in su SageMaker.

## Ambiente

```bash
uv sync        # crea .venv con le dipendenze di pyproject.toml
uv run jupyter lab
```

Librerie nuove rispetto agli algoritmi precedenti: `xgboost`, `shap` (facoltative `lightgbm`, `optuna`).
