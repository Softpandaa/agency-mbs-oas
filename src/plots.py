"""Figure of the report."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from config import FIGURE

BLUE, ORANGE = "#0072B2", "#E69F00"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def key_rate_dv01(key):
    """Key rate DV01 of both instruments, hatched to survive grayscale."""
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    x = np.arange(len(key))
    ax.bar(x - 0.2, key["Annuity"], 0.4, color=BLUE, label="Annuity")
    ax.bar(x + 0.2, key["Pass-through"], 0.4, color=ORANGE, edgecolor="white",
           hatch="///", label="Pass-through")
    ax.set_xticks(x, [name[:-1] for name in key.index])
    ax.set_xlabel("Key rate maturity (years)")
    ax.set_ylabel("DV01 per 100 of principal")
    ax.legend(frameon=False)
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE)
    plt.close(fig)
