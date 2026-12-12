# 01 – Tree Ensembles from scratch

**Scopo esclusivamente didattico**: capire come un albero sceglie gli split, perché un albero da solo va in overfitting, e come bagging e boosting combinano molti alberi. Solo NumPy (più matplotlib per i grafici); scikit-learn solo per i confronti.

## Riferimenti

- [patrickloeber/MLfromscratch – decision_tree.py](https://github.com/patrickloeber/MLfromscratch/blob/master/mlfromscratch/decision_tree.py) e [random_forest.py](https://github.com/patrickloeber/MLfromscratch/blob/master/mlfromscratch/random_forest.py): stessa impostazione degli algoritmi precedenti (classe con `fit`/`predict`, albero ricorsivo con nodi). Vanno estesi (regressione, ricerca dello split efficiente, OOB, importanza delle feature).
- [eriklindernoren/ML-From-Scratch – gradient_boosting.py](https://github.com/eriklindernoren/ML-From-Scratch/blob/master/mlfromscratch/supervised_learning/gradient_boosting.py) come spunto per il boosting.

## Requisiti

Un notebook per algoritmo, ognuno con il suo notebook di approfondimenti matematici (come nella lineare e nella logistica), più due notebook finali con l'esercizio e i confronti. Niente `src/` né `tests/`.

| Notebook | Contenuto |
|---|---|
| [`01_decision_tree.ipynb`](notebooks/01_decision_tree.ipynb) | Parte 1: intuizione su un mini-dataset di 20 vini, implementazione, controlli |
| [`02_random_forest.ipynb`](notebooks/02_random_forest.ipynb) | Parte 2: instabilità degli alberi, bootstrap, `max_features`, OOB, implementazione, controlli |
| [`03_gradient_boosting.ipynb`](notebooks/03_gradient_boosting.ipynb) | Parte 3: residui come gradiente, learning rate, early stopping, implementazione, controlli |
| `0X_..._approfondimenti.ipynb` | Dimostrazioni e perché di ogni algoritmo, con verifiche in codice; celle autonome. Crescono con i dubbi che nascono studiando |
| [`04_confronto_classificazione.ipynb`](notebooks/04_confronto_classificazione.ipynb) | Esercizio, punti 1–6: EDA, Gini/entropia, confine di decisione, bias/varianza, random forest |
| [`05_confronto_regressione.ipynb`](notebooks/05_confronto_regressione.ipynb) | Esercizio, punti 7–8: gradient boosting sul voto, confronto con albero, random forest e lineare, importanze |

**Riuso del codice tra notebook.** Le celle con le classi e le funzioni da riusare iniziano con `# export`; gli altri notebook le eseguono con `load_exported("01_decision_tree.ipynb")` (sei righe, definite in ogni notebook che le usa). Così ogni classe ha una sola versione, senza `src/`. Il dataset si scarica al primo avvio in `data/wine_quality.parquet`.

### Parte 1 – Albero di decisione (CART)
- Classe `DecisionTree(task="classification"|"regression", criterion="gini"|"entropy"|"mse", max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None, random_state=42)` con `fit(X, y)`, `predict(X)` e, per la classificazione, `predict_proba(X)`.
- **Commenti estesi** su: definizione di Gini, entropia e MSE; **guadagno** di uno split (impurità del padre meno media pesata dei figli); perché la ricerca è *greedy* e non garantisce l'albero ottimo; criteri di arresto; valore di una foglia (classe più frequente / proporzioni, media per la regressione).
- **Ricerca dello split efficiente**: per ogni feature, ordinare i valori e calcolare l'impurità di tutte le soglie candidate con **somme cumulative**, senza un doppio ciclo su righe e soglie. La versione ingenua va bene per capire, ma rende la random forest della parte 2 lentissima. Misurare il tempo delle due versioni.
- `max_features` (numero di feature estratte a caso a ogni nodo): inutile per un albero singolo, serve alla random forest.
- `feature_importances_`: somma delle riduzioni di impurità pesate per il numero di campioni, normalizzata a 1.
- Una funzione che stampa l'albero come regole leggibili (`se <feature> <= <soglia> e ... allora ...`), da confrontare con `sklearn.tree.export_text`.

### Parte 2 – Random forest
- Classe `RandomForest(task, n_estimators=100, max_depth=None, max_features="sqrt", bootstrap=True, oob_score=False, random_state=42)` che riusa `DecisionTree`.
- **Bootstrap** (campionamento con reinserimento) e **sottocampionamento delle feature** a ogni nodo; previsione come voto/media delle probabilità (classificazione) o media (regressione).
- **OOB score**: ogni albero valuta le righe rimaste fuori dal suo campione bootstrap. Spiegare perché è una stima "gratuita" dell'errore di generalizzazione e quale frazione di righe resta in media fuori da ogni campione (ricavarla, non solo misurarla).
- `feature_importances_` come media su tutti gli alberi.

### Parte 3 – Gradient boosting
- Classe `GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)` con loss quadratica: modello iniziale = media del target, poi a ogni passo un albero di regressione poco profondo addestrato sui **residui** (= gradiente negativo della loss quadratica) e sommato con il learning rate.
- `staged_predict(X)` (previsioni dopo ogni albero) e `train_loss_` per i grafici.
- Una cella markdown su **boosting come discesa del gradiente nello spazio delle funzioni**: mettere a confronto l'aggiornamento `w ← w − lr · ∇L(w)` della lineare con `F ← F + lr · h`, dove `h` approssima `−∇L(F)`. Spiegare il ruolo del learning rate (shrinkage) e perché si usano alberi poco profondi.
- **Early stopping**: scegliere il numero di alberi sul validation set con `staged_predict`.

### Controlli di correttezza (al posto dei test)
Celle con `assert`, confrontando con scikit-learn sugli stessi dati e iperparametri:
- `DecisionTree` contro `DecisionTreeClassifier`/`DecisionTreeRegressor` (`max_depth=3`): previsioni uguali su almeno il 99% delle righe di test (con valori a pari merito i due alberi possono scegliere split diversi); importanze delle feature entro 0.02.
- `RandomForest` contro `RandomForestClassifier`: accuratezza sul test entro 0.02 (la casualità rende impossibile un confronto esatto); OOB score entro 0.02 dall'accuratezza sul test.
- `GradientBoostingRegressor` contro quello di scikit-learn con `subsample=1.0`: MSE sul test entro l'1%. (Da scikit-learn 1.10 il parametro `criterion` del gradient boosting è deprecato e non ha effetto: gli split usano già l'errore quadratico.)
- Su dati sintetici con un effetto soglia (`y = 1 se x1 > 0.3 e x2 > 0.5`), un albero di profondità 2 ritrova le due soglie (tolleranza 0.05).

### Esercizio
Dataset medio: **Wine Quality** (6.497 vini portoghesi, rossi e bianchi; 11 feature chimiche; voto di qualità da 0 a 10 dato da esperti). Si carica con `ucimlrepo.fetch_ucirepo(id=186)`: `data.features` e `data.targets` contengono le 11 feature e `quality`; la colonna `color` (rosso/bianco) è solo in `data.original`.

**Scelta del target**: il compito principale è la **classificazione binaria** "vino buono" (`quality >= 7`, circa 20% positivi). Motivi: si confronta direttamente con la logistica della sezione precedente, con le stesse metriche (AUC, precision/recall) e lo stesso problema di sbilanciamento; e la classificazione è il caso del problema della sezione 02. La **regressione su `quality`** si usa nella parte 3, perché il gradient boosting con loss quadratica è per costruzione un regressore. Commentare nel notebook che `quality` è un voto intero e ordinale: trattarlo come un numero continuo è un'approssimazione.

1. Caricamento e breve EDA: distribuzione di `quality`, differenze tra rossi e bianchi (decidere se usare `color` come feature), **righe duplicate** (quante sono, e che effetto hanno sulla valutazione se una copia finisce nel train e una nel test?).
2. Split 80/20 stratificato (seed 42). Nessuno scaling: spiegare perché per gli alberi non serve.
3. **Albero**: training con Gini ed entropia; confronto delle regole apprese.
4. **Confine di decisione** su 2 feature (scegliere le due più importanti secondo l'albero): grafico con logistica (della sezione precedente, copiata nel notebook), albero, random forest e gradient boosting (versione di classificazione di scikit-learn, se l'estensione facoltativa non è fatta). Commentare la forma dei confini.
5. **Bias/varianza**: curva di errore train e test al variare di `max_depth` (1…20). Poi addestrare 50 alberi profondi su 50 campioni bootstrap e misurare la varianza delle loro previsioni sulle stesse righe di test, contro quella di una random forest: è il motivo per cui il bagging funziona.
6. **Random forest**: errore (test e OOB) al variare del numero di alberi (1…300) e di `max_features`.
7. **Gradient boosting** (regressione su `quality`): errore train e validation vs numero di alberi per 3 learning rate (es. 0.3, 0.1, 0.03); scelta del numero di alberi con early stopping; confronto con un albero di regressione singolo, con la random forest in regressione e con una regressione lineare.
8. Importanza delle feature dei tre modelli a confronto.

## Criteri di completamento
- Il notebook gira dall'inizio alla fine senza errori (gli `assert` passano).
- Fit della random forest da 100 alberi sul train in meno di 2 minuti (senza parallelismo).
- I grafici richiesti (confine di decisione, bias/varianza, errore vs numero di alberi) sono presenti e commentati.
- Ogni cella del notebook ha una breve spiegazione in markdown.

## Estensione facoltativa
**Gradient boosting per la classificazione** con log-loss: il modello iniziale è il log-odds della classe positiva, il gradiente negativo è `y − p` (lo stesso della logistica), le foglie si stimano con un passo di Newton (`Σ residui / Σ p(1−p)`). Verificare sul target binario contro `GradientBoostingClassifier`. È l'idea alla base di XGBoost, che usa sempre derivate prima e seconda.

## Fuori scope
Potatura cost-complexity (si vede con scikit-learn nella sezione 02), feature categoriche native, valori mancanti, istogrammi (binning delle feature come in `HistGradientBoosting` e LightGBM), parallelismo.
