"""Preprocessing di P1 (Bank Marketing), condiviso tra notebook e produzione.

Input: un DataFrame con le colonne `INPUT_FIELDS`, cioè solo ciò che la banca sa **prima** di
chiamare il cliente. Output: una **matrice solo numerica**, con colonne in ordine fisso:

    campi grezzi ──► ColumnTransformer ──► matrice numerica (`feature_names`)
                     (età, saldo, ...;       │
                      pdays → mediana        ├──► XGBoost (container built-in di SageMaker, input solo numerico)
                      + indicatore;          ├──► alberi e foresta di scikit-learn
                      one-hot)               └──► (con `linear=True` + StandardScaler) logistica

Perché il preprocessing è separato dal modello: in produzione il preprocessing gira nel container
scikit-learn e il modello nell'algoritmo built-in XGBoost, che accetta solo numeri (sezione 03).
Nei notebook le due parti si possono comporre in una `Pipeline`.

Solo componenti di scikit-learn, nessuna funzione nostra dentro il `ColumnTransformer`: il file
`preprocessor.joblib` si ricarica senza dover importare questo modulo (le funzioni NumPy `arcsinh` e
`log1p` della modalità `linear` sono ufunc, quindi picklabili per riferimento).

**Valori mancanti**: `SimpleImputer` riconosce solo `NaN`, non `None`, `""` o "unknown" (che arrivano da
Parquet con pandas 2, CSV, JSON, Athena). Prima di `preprocessor.transform` si passa sempre da
`normalize_input`, che li riporta tutti a `NaN`: senza, le colonne `*_unknown` e `poutcome_nonexistent`
resterebbero a zero in silenzio.

Compatibile con scikit-learn 1.4 (container SageMaker): `OneHotEncoder(sparse_output=...)`,
`drop="if_binary"`, `handle_unknown="ignore"`, `SimpleImputer(add_indicator=True)` esistono già.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

TARGET = "y"                # 1 = ha sottoscritto il deposito
CUSTOMER_ID = "customer_id"  # identificativo creato in data.py: non entra nel modello

# Campi della richiesta (schema di input): tutto ciò che è noto prima della chiamata.
INPUT_FIELDS = [
    "age", "job", "marital", "education", "default", "balance", "housing", "loan",
    "pdays", "previous", "poutcome",
]

# Feature del dataset escluse dal modello e motivo (01_eda §4: misurate con e senza).
EXCLUDED_FEATURES = {
    "duration": "durata della chiamata: nota solo a chiamata finita (e a durata 0 il risultato è già 'no')",
    "campaign": "conta anche il contatto in corso: nota solo a campagna conclusa; nessun guadagno misurabile",
    "month": "mese del contatto: identifica l'episodio di campagna (senza anno), non si trasferisce a una campagna nuova",
    "day": "giorno del mese del contatto (nel dataset si chiama `day_of_week`): stesso problema di `month`",
    "contact": "il 98% dei contatti con canale 'unknown' è del 2008: la categoria fa da proxy del periodo e in produzione il canale sarà sempre noto",
}

CATEGORIES = {
    "job": ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
            "self-employed", "services", "student", "technician", "unemployed", "unknown"],
    "marital": ["divorced", "married", "single"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "poutcome": ["failure", "other", "success", "nonexistent"],
}
BINARY_FEATURES = ["default", "housing", "loan"]   # "no" / "yes"
NUMERIC_FEATURES = ["age", "balance", "previous"]  # `pdays` ha un trattamento a parte (codice −1)

# Schema di input: tipi e valori ammessi (01_eda §3). `nullable`: il valore mancante è ammesso
# e diventa una categoria a sé (job, education: "unknown"; poutcome: "nonexistent", cioè mai contattato).
INPUT_SCHEMA: dict[str, dict] = {
    "age": {"type": "int", "min": 18, "max": 110},
    "job": {"type": "category", "allowed": CATEGORIES["job"][:-1], "nullable": True},
    "marital": {"type": "category", "allowed": CATEGORIES["marital"], "nullable": False},
    "education": {"type": "category", "allowed": CATEGORIES["education"][:-1], "nullable": True},
    "default": {"type": "category", "allowed": ["no", "yes"], "nullable": False},
    "balance": {"type": "int", "min": -1_000_000, "max": 100_000_000},
    "housing": {"type": "category", "allowed": ["no", "yes"], "nullable": False},
    "loan": {"type": "category", "allowed": ["no", "yes"], "nullable": False},
    "pdays": {"type": "int", "min": -1, "max": 10_000},   # −1 = mai contattato in una campagna precedente
    "previous": {"type": "int", "min": 0, "max": 1_000},
    "poutcome": {"type": "category", "allowed": CATEGORIES["poutcome"][:-1], "nullable": True},
}

NULLABLE_CATEGORICAL = ["job", "education", "contact", "poutcome"]  # hanno "unknown" nel dataset originale
MISSING_MARKERS = ("", "unknown")

# Nome leggibile delle colonne in uscita, per i grafici (la chiave è il nome in `feature_names`).
FEATURE_LABELS = {"missingindicator_pdays": "pdays_mai_contattato"}


def normalize_input(X: pd.DataFrame) -> pd.DataFrame:
    """Copia di `X` con ogni forma di "mancante" (`None`, `NaN`, `""`, `"unknown"`) portata a `NaN` nelle categoriche che ne ammettono.

    Da chiamare prima di `build_preprocessor().transform`, anche in produzione. Per `job` ed
    `education` il `NaN` diventa poi la categoria "unknown" (che è già quella del dataset originale);
    per `poutcome` diventa "nonexistent" (mai contattato).
    """
    out = X.copy()
    for col in NULLABLE_CATEGORICAL:
        if col in out.columns:
            s = out[col].astype(object)
            out[col] = s.where(s.notna() & ~s.isin(MISSING_MARKERS), np.nan)
    return out


def build_preprocessor(linear: bool = False) -> ColumnTransformer:
    """`ColumnTransformer` con uscita numerica, stesse colonne e stesso ordine in entrambe le modalità.

    - `age`, `balance`, `previous`: invariate; con `linear=True` `balance` passa da `arcsinh`
      (log con segno: il saldo è negativo nell'8% dei casi e ha una coda lunga) e `previous` da `log1p`.
      Per gli alberi una trasformazione monotona non cambia nulla, quindi in produzione si usano i valori grezzi.
    - `pdays`: −1 è un **codice** ("mai contattato"), non un numero di giorni. Si tratta come valore
      mancante: sostituito con la mediana dei contattati, più una colonna indicatore
      `missingindicator_pdays` (1 = mai contattato). La logistica non può usare −1 come un numero;
      un albero lo isolerebbe comunque con una soglia, ma così il modello è unico.
    - binarie (`default`, `housing`, `loan`): una colonna `<campo>_yes`.
    - categoriche: one-hot con categorie e ordine fissi. `job` ed `education` mancanti → "unknown"
      (è un'informazione: 01_eda §2); `poutcome` mancante → "nonexistent" (mai contattato prima,
      non è un vero mancante). Una modalità mai vista in training dà tutte zero (`handle_unknown="ignore"`).
    - Ogni altra colonna (`duration`, `month`, `customer_id`, ...) viene scartata (`remainder="drop"`).

    La standardizzazione non è qui: per la logistica si aggiunge uno `StandardScaler` dopo.
    """
    numeric = []
    for col in NUMERIC_FEATURES:
        if linear and col == "balance":
            step = FunctionTransformer(np.arcsinh, feature_names_out="one-to-one")
        elif linear and col == "previous":
            step = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
        else:
            step = "passthrough"
        numeric.append((col, step, [col]))

    def one_hot(cols, fill_value=None, drop=None):
        encoder = OneHotEncoder(
            categories=[CATEGORIES[c] if c in CATEGORIES else ["no", "yes"] for c in cols],
            drop=drop, handle_unknown="ignore", sparse_output=False,
        )
        if fill_value is None:
            return encoder
        return Pipeline([("impute", SimpleImputer(strategy="constant", fill_value=fill_value)), ("onehot", encoder)])

    return ColumnTransformer(
        [
            *numeric,
            ("pdays", SimpleImputer(missing_values=-1, strategy="median", add_indicator=True), ["pdays"]),
            ("binary", one_hot(BINARY_FEATURES, drop="if_binary"), BINARY_FEATURES),
            ("job_education", one_hot(["job", "education"], fill_value="unknown"), ["job", "education"]),
            ("marital", one_hot(["marital"]), ["marital"]),
            ("poutcome", one_hot(["poutcome"], fill_value="nonexistent"), ["poutcome"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Nomi delle colonne in uscita, nell'ordine in cui le vede il modello."""
    return [str(name) for name in preprocessor.get_feature_names_out()]


def source_feature(column: str) -> str:
    """Campo di input da cui nasce una colonna in uscita: 'job_retired' → 'job', 'missingindicator_pdays' → 'pdays'."""
    for field in sorted(INPUT_FIELDS, key=len, reverse=True):
        if column == field or column.startswith(field + "_") or column.endswith("_" + field):
            return field
    return column


def save_feature_names(preprocessor: ColumnTransformer, path: Path) -> list[str]:
    """Scrive `feature_names.json`: l'ordine delle colonne su cui si allena (e si valuta) XGBoost."""
    names = feature_names(preprocessor)
    Path(path).write_text(json.dumps(names, indent=2, ensure_ascii=False) + "\n")
    return names


def validate_input(X: pd.DataFrame) -> list[str]:
    """Controlla `X` contro `INPUT_SCHEMA` e l'identificativo. Restituisce la lista degli errori (vuota se valido)."""
    errors = []
    missing = [c for c in INPUT_FIELDS if c not in X.columns]
    if missing:
        return [f"campi mancanti: {missing}"]
    X = normalize_input(X)
    for col, rule in INPUT_SCHEMA.items():
        s = X[col]
        if rule["type"] == "int":
            if s.isna().any():
                errors.append(f"{col}: valori mancanti")
                continue
            if not pd.api.types.is_numeric_dtype(s) or not np.all(np.mod(s, 1) == 0):
                errors.append(f"{col}: atteso un intero")
                continue
            if (s < rule["min"]).any():
                errors.append(f"{col}: valori < {rule['min']}")
            if (s > rule["max"]).any():
                errors.append(f"{col}: valori > {rule['max']}")
        else:
            if s.isna().any() and not rule["nullable"]:
                errors.append(f"{col}: valori mancanti")
            unknown = set(s.dropna()) - set(rule["allowed"])
            if unknown:
                errors.append(f"{col}: modalità non ammesse {sorted(unknown)}")
    return errors
