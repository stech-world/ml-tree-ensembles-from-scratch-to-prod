"""Metriche di business di P1: quante sottoscrizioni si ottengono con le N chiamate disponibili.

Il call center può fare `k` chiamate su `n` clienti in lista. Un modello serve a decidere **chi**:
conta solo l'ordinamento per punteggio. Tutte le funzioni lavorano su array `y_true` (0/1) e
`scores` (più alto = da chiamare prima).

**Pareggi nei punteggi.** Un albero poco profondo ha poche foglie, quindi molti clienti con lo
stesso punteggio; le due baseline (casuale, regola semplice) sono per costruzione "a pareggio".
Con un pareggio a cavallo del `k`-esimo posto non si sa quali clienti del gruppo vengano chiamati:
le funzioni restituiscono il **valore atteso** se si scelgono a caso (interpolazione lineare dentro
il gruppo). Con punteggi tutti diversi coincide col conteggio esatto, e le baseline si esprimono
semplicemente con punteggi costanti, senza estrazioni casuali.
"""

from __future__ import annotations

import numpy as np

# Ipotesi economiche (README del problema): parametri, da cambiare qui.
COST_PER_CALL = 5.0         # € di tempo dell'operatore per ogni chiamata
VALUE_PER_CONVERSION = 50.0  # € di margine atteso per ogni deposito sottoscritto
BUDGET_FRACTIONS = (0.05, 0.10, 0.20)  # quota di clienti della lista che si può chiamare
DEFAULT_BUDGET = 0.10


def k_from_fraction(n: int, fraction: float = DEFAULT_BUDGET) -> int:
    """Numero di chiamate per un budget espresso come frazione della lista."""
    return int(round(n * fraction))


def _cumulative(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    """Clienti chiamati e sottoscrizioni cumulate, a ogni cambio di punteggio (da (0, 0) a (n, totale))."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]  # ultimo elemento di ogni gruppo a pari punteggio
    called = np.r_[0, ends + 1]
    conversions = np.r_[0.0, np.cumsum(y)[ends]]
    return called, conversions


def conversions_at_k(y_true, scores, k: int) -> float:
    """Sottoscrizioni tra i primi `k` clienti per punteggio (valore atteso se ci sono pareggi al confine)."""
    called, conversions = _cumulative(y_true, scores)
    return float(np.interp(k, called, conversions))


def lift_at_k(y_true, scores, k: int) -> float:
    """Tasso di conversione nei primi `k` diviso il tasso medio della lista (1 = come chiamare a caso)."""
    y = np.asarray(y_true)
    return (conversions_at_k(y, scores, k) / k) / y.mean()


def profit_at_k(
    y_true, scores, k: int, value: float = VALUE_PER_CONVERSION, cost: float = COST_PER_CALL
) -> float:
    """Profitto in €: `conversioni × value − k × cost`."""
    return conversions_at_k(y_true, scores, k) * value - k * cost


def gain_curve(y_true, scores, n_points: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """Curva di guadagno cumulato: frazione di sottoscrizioni catturate al variare della frazione di clienti chiamati."""
    called, conversions = _cumulative(y_true, scores)
    fractions = np.linspace(0, 1, n_points)
    return fractions, np.interp(fractions * called[-1], called, conversions) / conversions[-1]


def lift_curve(y_true, scores, n_points: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Curva di lift: tasso di conversione nei primi `x%` clienti diviso il tasso medio (parte da 1%)."""
    fractions, gain = gain_curve(y_true, scores, n_points + 1)
    fractions, gain = fractions[1:], gain[1:]
    return fractions, gain / fractions


def reference_scores(y_true) -> dict[str, np.ndarray]:
    """Punteggi dei due riferimenti per le curve: modello casuale (tutti pari) e perfetto (il target stesso)."""
    y = np.asarray(y_true, dtype=float)
    return {"casuale": np.zeros(len(y)), "perfetto": y}


def business_report(y_true, scores, fractions=BUDGET_FRACTIONS) -> dict[str, float]:
    """Conversioni, lift e profitto per ogni budget, in un dizionario piatto (chiavi `conv_10`, `lift_10`, `profit_10`)."""
    y = np.asarray(y_true)
    out = {}
    for f in fractions:
        k, tag = k_from_fraction(len(y), f), int(round(f * 100))
        out[f"conv_{tag}"] = conversions_at_k(y, scores, k)
        out[f"lift_{tag}"] = lift_at_k(y, scores, k)
        out[f"profit_{tag}"] = profit_at_k(y, scores, k)
    return out


def rule_scores(poutcome) -> np.ndarray:
    """Baseline "regola semplice": prima chi ha `poutcome = success`, poi tutti gli altri alla pari (cioè a caso)."""
    return (np.asarray(poutcome) == "success").astype(float)
