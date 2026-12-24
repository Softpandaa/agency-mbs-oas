"""Pass-through cash flows, present values and the option-adjusted spread."""

import numpy as np
from scipy.optimize import brentq

from config import COUPON, NOTE_RATE, PRICE, PRINCIPAL, TERM
from curve import PAYMENTS


def cash_flows(smm):
    """Investor cash flows for the monthly prepayment rates smm (paths, months)."""
    rate = NOTE_RATE / 12
    balance = np.full(len(smm), PRINCIPAL)
    flows = np.empty(smm.shape)
    for m in range(TERM):
        scheduled = balance * rate / ((1 + rate) ** (TERM - m) - 1)
        prepaid = smm[:, m] * (balance - scheduled)
        flows[:, m] = scheduled + prepaid + COUPON / 12 * balance
        balance = balance - scheduled - prepaid
    return flows


def annuity():
    """Cash flows of the same mortgage without prepayment."""
    return cash_flows(np.zeros((1, TERM)))


def values(flows, D, spread):
    """Present value on each path at the given spread."""
    return (flows * D * np.exp(-spread * PAYMENTS)).sum(axis=1)


def mean_se(x):
    """Mean and standard error over the antithetic pairs."""
    pairs = (x[:len(x) // 2] + x[len(x) // 2:]) / 2
    return pairs.mean(), pairs.std(ddof=1) / np.sqrt(len(pairs))


def option_adjusted_spread(flows, D):
    """Spread that equates the average present value with PRICE, and its standard error."""
    spread = brentq(lambda s: values(flows, D, s).mean() - PRICE, -0.05, 0.2, xtol=1e-12)
    slope = values(flows * PAYMENTS, D, spread).mean()
    return spread, mean_se(values(flows, D, spread))[1] / slope
