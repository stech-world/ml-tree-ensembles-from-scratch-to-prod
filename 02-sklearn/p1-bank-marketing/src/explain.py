"""Motivazioni delle posizioni in classifica (reason codes) per il modello XGBoost di P1.

Per ogni cliente il modello produce un punteggio nello spazio dei **log-odds**; XGBoost sa scomporlo
in contributi additivi per colonna con `predict(..., pred_contribs=True)`: sono esattamente i
**valori SHAP** per alberi (stesso algoritmo di `shap.TreeExplainer`), senza bisogno della libreria
`shap`. Questo serve in produzione, dove il codice deve restare leggero e si porta dietro solo `xgboost`.

    log_odds(cliente) = valore_base + Σ_j contributo_j(cliente)

Il `valore_base` è il log-odds medio del train; un contributo positivo "spinge in alto nella lista".
I contributi delle colonne one-hot della stessa variabile (`job_retired`, `job_student`, ...) si
sommano: i valori SHAP sono additivi, quindi il contributo del gruppo è la somma dei contributi.
`pdays` e il suo indicatore "mai contattato" diventano un'unica motivazione.

Funziona con un `XGBClassifier` o con un `Booster` caricato da `model.json`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from .pipeline import feature_names, source_feature

BASE_VALUE = "base_value"

_POUTCOME_TEXT = {
    "success": "ha sottoscritto nella campagna precedente",
    "failure": "nella campagna precedente non ha sottoscritto",
    "other": "esito della campagna precedente: altro",
    "nonexistent": "non era stato contattato in una campagna precedente",
}
_JOB_TEXT = {
    "admin.": "impiegato/a amministrativo/a", "blue-collar": "operaio/a", "entrepreneur": "imprenditore/imprenditrice",
    "housemaid": "addetto/a ai servizi domestici", "management": "dirigente/quadro", "retired": "pensionato/a",
    "self-employed": "lavoratore/lavoratrice autonomo/a", "services": "addetto/a ai servizi", "student": "studente/studentessa",
    "technician": "tecnico/a", "unemployed": "disoccupato/a", "unknown": "non nota",
}
_MARITAL_TEXT = {"married": "sposato/a", "single": "celibe/nubile", "divorced": "divorziato/a o vedovo/a"}
_EDUCATION_TEXT = {"primary": "primaria", "secondary": "secondaria", "tertiary": "universitaria", "unknown": "non nota"}


def _number(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def _text(field: str, row: pd.Series) -> str:
    """Frase per una feature, dal valore grezzo del cliente (`row`)."""
    value = row[field] if field in row.index else None
    if field == "poutcome":
        return _POUTCOME_TEXT[value if pd.notna(value) else "nonexistent"]
    if field == "pdays":
        if row["pdays"] < 0:
            return "mai contattato in una campagna precedente"
        return f"ultimo contatto della campagna precedente {int(row['pdays'])} giorni fa"
    if field == "previous":
        n = int(row["previous"])
        return "nessun contatto prima di questa campagna" if n == 0 else (
            f"{n} {'contatto' if n == 1 else 'contatti'} prima di questa campagna"
        )
    if field == "age":
        return f"età: {int(row['age'])} anni"
    if field == "balance":
        b = row["balance"]
        return f"saldo medio annuo di {_number(b)} €" if b >= 0 else f"saldo medio annuo negativo ({_number(b)} €)"
    if field == "job":
        return f"professione: {_JOB_TEXT[value if pd.notna(value) else 'unknown']}"
    if field == "marital":
        return f"stato civile: {_MARITAL_TEXT[value]}"
    if field == "education":
        return f"istruzione: {_EDUCATION_TEXT[value if pd.notna(value) else 'unknown']}"
    if field == "default":
        return "ha un credito in sofferenza" if value == "yes" else "nessun credito in sofferenza"
    if field == "housing":
        return "ha un mutuo casa" if value == "yes" else "non ha un mutuo casa"
    if field == "loan":
        return "ha un prestito personale" if value == "yes" else "non ha prestiti personali"
    return field


def best_booster(model) -> xgb.Booster:
    """Il `Booster` con **solo** gli alberi fino all'early stopping (`best_iteration`).

    Con early stopping XGBoost continua per `early_stopping_rounds` alberi dopo il migliore.
    `XGBClassifier.predict` usa solo i primi `best_iteration + 1`, ma `Booster.predict` (e quindi
    `pred_contribs`, e il file salvato) li usa **tutti**: le motivazioni non sommerebbero al
    punteggio. Troncare il booster, e salvare quello, toglie ogni ambiguità.
    """
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    best = getattr(model, "best_iteration", None) if hasattr(model, "get_booster") else None
    return booster[: best + 1] if best is not None else booster


def contributions(model, preprocessor, X: pd.DataFrame, group: bool = True) -> pd.DataFrame:
    """Contributi al log-odds di ogni colonna (o campo, con `group=True`) per ogni cliente, più `base_value`.

    Proprietà: `contributions(...).sum(axis=1)` è il log-odds del modello (il margine, prima della sigmoide).
    """
    Z = np.asarray(preprocessor.transform(X), dtype=float)
    raw = best_booster(model).predict(xgb.DMatrix(Z), pred_contribs=True)   # (n, colonne + 1): l'ultima è il valore base
    names = feature_names(preprocessor)
    out = pd.DataFrame(raw[:, :-1], index=X.index, columns=names)
    if group:
        out = out.T.groupby(source_feature, sort=False).sum().T
    out[BASE_VALUE] = raw[:, -1]
    return out


def top_reasons(model, preprocessor, X: pd.DataFrame, top_k: int = 3, min_contribution: float = 0.05) -> list[list[str]]:
    """Per ogni cliente, le (al massimo) `top_k` motivazioni che più lo spingono **in alto** nella lista, in frasi.

    Una motivazione conta solo se il suo contributo supera `min_contribution` (in log-odds, cioè
    un aumento relativo delle odds di circa il 5%): un cliente senza spinte forti ha meno di
    `top_k` frasi, invece di motivazioni irrilevanti. Il valore va riletto sul rapporto con le odds:
    `exp(contributo)` è il fattore per cui la feature moltiplica le odds di sottoscrizione.
    """
    contrib = contributions(model, preprocessor, X).drop(columns=BASE_VALUE)
    reasons = []
    for (_, row), (_, c) in zip(X.iterrows(), contrib.iterrows()):
        best = c[c > min_contribution].sort_values(ascending=False).head(top_k)
        reasons.append([_text(field, row) for field in best.index])
    return reasons
