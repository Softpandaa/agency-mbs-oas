"""Discount curve, its extension beyond 30 years, and the par swap rates that shift it."""

import numpy as np
import pandas as pd

from config import (CURVE_END, DATA, DAY_COUNT, DECAY, DELAY, HORIZON, LAST_FORWARD,
                    LONG_FORWARD, PERIOD, SWAP_PERIOD, TERM, VALUATION)

START = pd.Timestamp(VALUATION)
TIMES = np.array([(START + pd.DateOffset(months=m) - START).days
                  for m in range(HORIZON + 1)]) / 365    # month ends
PAYMENTS = TIMES[1:TERM + 1] + DELAY / 365               # dates of the investor cash flows
GRID = TIMES[::PERIOD]                                   # reset dates of the forward rates
ACCRUAL = np.diff(GRID)
SHORT = 6 // PERIOD                                      # grid index of the six-month swap
ANNUAL = np.arange(SWAP_PERIOD, 12 * CURVE_END + 1, SWAP_PERIOD) // PERIOD
LADDER = np.append(SHORT, ANNUAL)                        # maturities of the par swaps


def load():
    """Discount factors on GRID, log-linear between the nodes and extended beyond CURVE_END."""
    nodes = pd.read_csv(DATA / "discount_curve.csv")

    def log_discount(T):
        return np.interp(T, nodes.maturity, np.log(nodes.discount))

    def forward(window):
        return (log_discount(CURVE_END - window) - log_discount(CURVE_END)) / window

    start, level = forward(LAST_FORWARD), forward(LONG_FORWARD)
    x = np.maximum(GRID - CURVE_END, 0)
    tail = level * x + (start - level) * DECAY * (1 - np.exp(-x / DECAY))
    return np.exp(log_discount(np.minimum(GRID, CURVE_END)) - tail)


def discount(T, P):
    """Discount factors at the maturities T, log-linear between the points of GRID."""
    return np.exp(np.interp(T, GRID, np.log(P)))


def forwards(P):
    """Simple forward rates L_i(0)."""
    return (P[:-1] / P[1:] - 1) / ACCRUAL


def fixed_accruals(times):
    """ACT/360 accruals between consecutive payment times."""
    return DAY_COUNT * np.diff(times)


def par_rates(P):
    """Par swap rates on LADDER. The six-month swap pays once, the others pay annually."""
    annuity = np.cumsum(P[ANNUAL] * fixed_accruals(GRID[np.append(0, ANNUAL)]))
    six_month = (1 / P[SHORT] - 1) / (DAY_COUNT * GRID[SHORT])
    return np.append(six_month, (1 - P[ANNUAL]) / annuity)


def shifted(P, shift):
    """Discount factors after adding shift to the par swap rates."""
    six_month, *annual = par_rates(P) + shift
    fixed, annuity = [1 / (1 + six_month * DAY_COUNT * GRID[SHORT])], 0
    for rate, accrual in zip(annual, fixed_accruals(GRID[np.append(0, ANNUAL)])):
        fixed.append((1 - rate * annuity) / (1 + rate * accrual))
        annuity += accrual * fixed[-1]
    change = np.log(fixed) - np.log(P[LADDER])
    return P * np.exp(np.interp(GRID, np.append(0, GRID[LADDER]), np.append(0, change)))
