"""Stile dei grafici dei notebook (solo studio: non serve in produzione).

Palette categorica con ordine fisso (blu, arancio, acqua: le prime tre tinte validano anche per
scatter e piccoli multipli, anche per chi non distingue i colori), grigi per i riferimenti
(modello casuale, modello perfetto), griglia tenue, niente bordi superiore e destro.
Arancio e acqua hanno poco contrasto su fondo bianco: i grafici li usano sempre con
etichette dirette o legenda.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
INK, MUTED, GRID, REFERENCE = "#191919", "#666666", "#e6e6e6", "#9c9c9c"


def set_style() -> None:
    """Imposta gli `rcParams` di matplotlib per tutti i grafici del notebook."""
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.dpi": 100, "figure.figsize": (7.5, 4.2),
        "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlepad": 10,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": GRID, "axes.linewidth": 1,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.prop_cycle": cycler(color=SERIES),
        "lines.linewidth": 2, "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 9,
    })


def label_end(ax, x, y, text, color, dx=0.01, **kwargs) -> None:
    """Etichetta diretta a destra dell'ultimo punto di una linea (in alternativa alla legenda)."""
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", color=color,
                va="center", fontsize=9, **kwargs)


def rate_bars(ax, rates, counts, overall: float, title: str, color: str = BLUE, fmt: str = "{:.0%}") -> None:
    """Barre orizzontali del tasso di conversione per modalità, con il tasso medio come riferimento.

    `rates` e `counts` sono Series con lo stesso indice (nell'ordine in cui vanno disegnate, dall'alto).
    """
    y = np.arange(len(rates))[::-1]
    ax.barh(y, rates.values, color=color, height=0.62)
    ax.axvline(overall, color=REFERENCE, lw=1.2, ls="--")
    ax.set_yticks(y, [str(i) for i in rates.index])
    ax.grid(axis="y", visible=False)
    for yi, r, n in zip(y, rates.values, counts.loc[rates.index].values):
        ax.annotate(f"{fmt.format(r)}  (n={n:,})".replace(",", "."), (r, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=MUTED)
    ax.set_xlim(0, max(rates.max() * 1.45, overall * 1.6))
    ax.set_title(title)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
