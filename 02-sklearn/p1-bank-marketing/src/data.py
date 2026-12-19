"""Dati di P1 (Bank Marketing): download da UCI, copia locale in Parquet, preparazione e split.

Uso tipico nei notebook:

    raw = load_raw()                       # scarica la prima volta, poi legge data/raw/bank_marketing.parquet
    df = prepare(raw)                      # indice = customer_id, colonna `day`, target y in 0/1
    train, val, test = split(df)           # 70/15/15 stratificato, seed 42
    X_train, y_train = train[INPUT_FIELDS], train[TARGET]
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .pipeline import CUSTOMER_ID, INPUT_FIELDS, TARGET, normalize_input  # noqa: F401  (riesportati per comodità)

UCI_ID = 222
SEED = 42
PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_DIR / "data" / "raw" / "bank_marketing.parquet"
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Dataset grezzo (16 feature + `y`). Scarica da UCI se la copia locale non c'è.

    `ucimlrepo` restituisce già NaN al posto delle categorie "unknown" (in `job`, `education`,
    `contact`, `poutcome`). Le righe sono nell'ordine del file originale, che è cronologico.
    """
    path = Path(path)
    if path.exists():
        return pd.read_parquet(path)
    from ucimlrepo import fetch_ucirepo  # import locale: serve solo al primo avvio

    dataset = fetch_ucirepo(id=UCI_ID)
    raw = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(path)
    return raw


def data_version(path: Path = RAW_PATH) -> str:
    """Impronta del file dei dati (SHA-256, prime 12 cifre): identifica la versione usata."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Rinomina, codifica il target e crea l'identificativo del cliente.

    - `day_of_week` è in realtà il **giorno del mese** (1–31): diventa `day`.
    - `y` diventa 0/1.
    - Il dataset non ha un ID: `customer_id` = posizione nel file originale (`C00001`, ...). È un
      identificativo di comodo, stabile finché il file non cambia; non entra nel modello.
    - I valori mancanti delle categoriche diventano `NaN` (`normalize_input`): da Parquet con pandas 2
      arriverebbero come `None`, che `SimpleImputer` non riconosce.
    - Nessun'altra pulizia: `pdays = -1` e il trattamento dei mancanti li gestisce `build_preprocessor`,
      che in produzione riceve gli stessi campi grezzi.
    """
    df = normalize_input(raw.rename(columns={"day_of_week": "day"}))
    df[TARGET] = (df[TARGET] == "yes").astype(int)
    df.index = pd.Index([f"C{i:05d}" for i in range(1, len(df) + 1)], name=CUSTOMER_ID)
    return df


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train/validation/test 70/15/15, stratificato su `y`, seed 42.

    Due chiamate a `train_test_split`: prima si toglie il test (15%), poi dal resto il validation
    (`0.15 / 0.85` del resto è il 15% del totale). Il validation serve per early stopping e tuning;
    il test si guarda una volta sola, alla fine.
    """
    train_val, test = train_test_split(df, test_size=0.15, stratify=df[TARGET], random_state=SEED)
    train, val = train_test_split(train_val, test_size=0.15 / 0.85, stratify=train_val[TARGET], random_state=SEED)
    return train, val, test


def add_period(df: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge `year` (2008, 2009, 2010) dedotto dalla sequenza dei mesi lungo le righe.

    L'anno non c'è nel dataset, ma le righe sono in ordine cronologico: ogni volta che il mese
    "torna indietro" (es. da dicembre a gennaio) l'anno aumenta. Solo per l'analisi (EDA e stress
    test temporale): non è una feature del modello. Presuppone le righe nell'ordine originale.
    """
    month_n = df["month"].map({m: i for i, m in enumerate(MONTHS, start=1)})
    out = df.copy()
    out["year"] = 2008 + (month_n.diff() < 0).cumsum().to_numpy()
    out["month_n"] = month_n
    out["row"] = np.arange(len(out))
    return out
