# P1 – Campagna di telemarketing bancario (studio)

**Contesto**: una banca promuove un deposito a termine con campagne di telemarketing. Il call center ha un budget fisso: per ogni campagna può fare **N chiamate**, molte meno dei clienti in lista. Il modello deve ordinare i clienti per probabilità di sottoscrizione, così che le N chiamate vadano a quelli più promettenti.

**Dataset**: [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), UCI id `222` (versione `bank-full`): 45.211 contatti di una banca portoghese, maggio 2008 – novembre 2010, 16 feature.

**Target**: `y` (`yes` = ha sottoscritto il deposito), circa 12% positivi.

## Note sul dataset (da verificare in EDA)
- `ucimlrepo` restituisce già NaN al posto delle categorie `unknown` (in `job`, `education`, `contact`, `poutcome`): decidere caso per caso se "non so" è un'informazione (categoria a sé) o un vero mancante. Ricordare che XGBoost gestisce i NaN in modo nativo, la logistica no.
- La colonna `day_of_week` è in realtà il **giorno del mese** (1–31) del contatto: rinominarla in `data.py` (es. `day`).
- `pdays = -1` significa "mai contattato in una campagna precedente": è un codice, non un numero di giorni. Come lo tratta un albero? E la logistica?
- `balance` (saldo medio annuo in euro) può essere negativo e ha una coda molto lunga.
- Secondo la documentazione le righe sono **in ordine cronologico**, ma l'anno non c'è. Verificarlo (sequenza dei mesi lungo le righe) e guardare come varia il tasso di conversione lungo il dataset. Decidere e motivare: split casuale stratificato o split temporale (le ultime righe come test)? Quale dei due somiglia di più a come verrà usato il modello?

## Disponibilità delle feature (da fare per prima cosa)
Il modello verrà usato **prima** di chiamare il cliente, per decidere se chiamarlo. In `01_eda.ipynb`, per **ogni** feature, una tabella:

| Feature | Significato | Nota prima della chiamata? (sì / no / dubbio) | Motivazione |
|---|---|---|---|

Usare la descrizione delle variabili sulla pagina UCI. Per le feature segnate "no" o "dubbio": misurare quanto cambiano le metriche tenendole o togliendole, spiegare perché e decidere quali entrano nel modello finale. Il modello finale usa **solo** feature disponibili al momento della decisione; quelle escluse vanno elencate in `metrics.json` con il motivo.

## Metrica di business
L'accuratezza qui non serve (chiamare nessuno dà già l'88% di accuratezza). Conta **quante sottoscrizioni si ottengono con le N chiamate disponibili**.

- Budget: N = **10%** dei clienti della lista (parametro; mostrare anche 5% e 20%).
- Economia (ipotesi, da tenere come parametri in `business.py`): una chiamata costa **5 €** (tempo dell'operatore), un deposito sottoscritto vale **50 €** di margine atteso.
- Implementare in `src/business.py`:
  - `conversions_at_k(y_true, scores, k)`: sottoscrizioni tra i primi `k` clienti per punteggio;
  - `lift_at_k`: tasso di conversione nei primi `k` diviso il tasso medio;
  - `profit_at_k`: `conversioni × 50 − k × 5`;
  - **curva di guadagno cumulato** (frazione di sottoscrizioni catturate al variare della frazione di clienti chiamati) e **curva di lift**, con il modello casuale e il modello perfetto come riferimento.
- Baseline:
  - **casuale**: chiamare N clienti a caso;
  - **regola semplice**: chiamare prima i clienti con `poutcome = success` (hanno già sottoscritto in una campagna precedente), poi gli altri a caso fino a N.

## Domande a cui rispondere
- Quante sottoscrizioni in più (e quanto profitto in più) porta il modello rispetto alle due baseline e alla logistica, a parità di N?
- La differenza tra logistica e alberi è grande o piccola? Dove si vede (quali feature, quali interazioni)? Usare la spiegabilità per rispondere.
- Con il budget fisso conta solo l'**ordinamento** dei clienti. Se il budget fosse libero, chi converrebbe chiamare? (Chi ha `probabilità × 50 > 5`.) Per rispondere servono probabilità **calibrate**: lo sono? `scale_pos_weight` le peggiora come `class_weight` peggiorava quelle della logistica?
- Random forest e gradient boosting: quale funziona meglio qui, e quale è più sensibile agli iperparametri?
- Il tuning quanto migliora rispetto agli iperparametri di default? Vale il costo?

## Spiegabilità (`03_explainability.ipynb`)
- **Importanza delle feature** del modello scelto in tre modi: riduzione di impurità (o "gain" di XGBoost), **permutation importance** sul test (`sklearn.inspection.permutation_importance`), SHAP medio assoluto. Le classifiche coincidono? Se no, perché? (Pensare alle feature con molti valori distinti.)
- **SHAP** con `shap.TreeExplainer`: summary plot, dependence plot delle 3 feature più importanti (si vedono interazioni?), waterfall di 3 clienti (uno in cima alla lista, uno in fondo, uno al confine delle N chiamate).
- **Partial dependence e ICE** (`sklearn.inspection.PartialDependenceDisplay`) per le stesse feature: confrontare con le forme che la logistica era costretta a usare (rette nel log-odds).
- Una funzione `top_reasons(model, preprocessor, X, top_k=3)` in `src/explain.py` che, per ogni cliente, restituisce le 3 feature che più lo spingono in alto nella lista, in frasi leggibili per l'operatore del call center ("ha sottoscritto nella campagna precedente").

## Vincoli che arrivano dalla produzione (sezione 03)
- In produzione il modello gira come **algoritmo built-in XGBoost** di SageMaker: niente codice nostro dentro il container del modello, input solo numerico in CSV senza intestazione. Il preprocessing va quindi tenuto separato (`build_preprocessor()`) e la sua uscita deve essere esattamente la matrice su cui si allena XGBoost.
- Gli iperparametri scelti vanno salvati in `metrics.json` in una forma riusabile come punto di partenza per il tuning in cloud (nomi dei parametri di XGBoost, non dei wrapper sklearn).
- Lo schema di input (nomi, tipi, categorie ammesse) deve contenere **solo** le feature disponibili prima della chiamata, più un identificativo del cliente che non entra nel modello. Il dataset non ha un ID: crearne uno in `data.py`.
- La lista prodotta in produzione serve al call center: oltre al punteggio, per ogni cliente deve poter riportare la posizione in classifica e le motivazioni principali.

## Struttura
```
notebooks/   01_eda.ipynb, 02_modeling.ipynb, 03_explainability.ipynb
src/         data.py, pipeline.py, business.py, explain.py
data/        raw/ (non versionata)
artifacts/   preprocessor.joblib, model.json, feature_names.json, metrics.json
```
