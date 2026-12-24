"""Three-factor lognormal LIBOR market model on compounded SOFR forward rates."""

import numpy as np
from scipy.interpolate import CubicSpline

from config import CURVE_END, DECAY, HORIZON, PERIOD, Q_KNOTS, REFINANCE_TENOR, SWAP_PERIOD
from curve import ACCRUAL, GRID, PAYMENTS, TIMES, fixed_accruals, forwards

NODES, WEIGHTS = np.polynomial.legendre.leggauss(16)
PERIODS = np.arange(HORIZON) // PERIOD                   # forward rate period of each month
ELAPSED = (TIMES[:-1] - GRID[PERIODS]) / ACCRUAL[PERIODS]    # share of the period elapsed


class Volatility:
    """sigma_i(t) = q(T_i) g(T_i - t) and the factor loadings of the correlation."""

    def __init__(self, abcd, log_q, log_loading):
        self.abcd, self.loading = abcd, np.exp(log_loading)
        self.spline = CubicSpline(Q_KNOTS, log_q, bc_type="natural")

    def q(self, T):
        x = np.maximum(T - CURVE_END, 0)
        bridge = self.spline(CURVE_END, 1) * DECAY * (1 - np.exp(-x / DECAY))
        return np.exp(self.spline(np.clip(T, Q_KNOTS[0], CURVE_END)) + bridge)

    def g(self, tau):
        a, b, c, d = self.abcd
        return (a + b * tau) * np.exp(-c * tau) + d

    def loadings(self, T):
        """Unit vectors e(T), with correlation e(T_i)'e(T_j)."""
        T = np.asarray(T, float)
        alpha2, alpha3, tau2, tau3 = self.loading
        v = np.stack([np.ones_like(T), alpha2 * np.exp(-T / tau2),
                      alpha3 * T / tau3 * np.exp(-T / tau3)], axis=-1)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def futures_vol(options, vol):
    """Model normal volatility (bp) of each futures option."""
    expiry, reset, rate = (options[c].to_numpy() for c in ("expiry", "reset", "rate"))
    t = expiry[:, None] * (NODES + 1) / 2
    variance = vol.g(reset[:, None] - t) ** 2 @ WEIGHTS / 2
    return 1e4 * rate * vol.q(reset) * np.sqrt(variance)


def swaption_vol(expiry, tenor, P, vol):
    """Model normal volatility (bp) of a swaption, with the swap weights frozen at time zero."""
    m, n = round(12 * expiry / PERIOD), round(12 * (expiry + tenor) / PERIOD)
    dates = np.arange(m, n + 1, SWAP_PERIOD // PERIOD)
    annuity = P[dates[1:]] @ fixed_accruals(GRID[dates])
    T = GRID[m:n]
    weighted = (P[m:n] - P[m + 1:n + 1]) / annuity * vol.q(T)
    t = GRID[m] * (NODES + 1) / 2
    factors = vol.loadings(T).T @ (weighted[:, None] * vol.g(T[:, None] - t))
    return 1e4 * np.sqrt((factors ** 2).sum(axis=0) @ WEIGHTS / 2)


def _drift(L, accrual, sigma, E):
    """Spot measure drift of the live forward rates."""
    w = accrual * L / (1 + accrual * L) * sigma
    return sigma * sum(E[:, f] * np.cumsum(w * E[:, f], axis=1) for f in range(3))


def swap_rate(L, month):
    """Refinancing swap rate on each path at a month end."""
    k = PERIODS[month]
    payments = month + np.arange(SWAP_PERIOD, REFINANCE_TENOR + 1, SWAP_PERIOD)
    growth = np.log1p(ACCRUAL[k:PERIODS[payments[-1]] + 1] * L[:, k:PERIODS[payments[-1]] + 1])
    whole = np.cumsum(growth, axis=1) - growth    # log growth from T_k to each reset date
    periods = PERIODS[payments] - k
    log_growth = whole[:, periods] + ELAPSED[payments] * growth[:, periods]
    fixed = np.exp(ELAPSED[month] * growth[:, [0]] - log_growth)
    return (1 - fixed[:, -1]) / (fixed @ fixed_accruals(TIMES[np.append(month, payments)]))


def simulate(P, vol, z):
    """Payment date discount factors and start-of-month swap rates, on antithetic paths."""
    z = np.concatenate([z, -z])
    paths, steps, _ = z.shape
    q, E = vol.q(GRID[:-1]), vol.loadings(GRID[:-1])
    L = np.tile(forwards(P), (paths, 1))
    log_account = np.zeros(paths)    # at the last reset date
    D, S = np.empty((paths, steps)), np.empty((paths, steps))
    for n in range(steps):
        S[:, n] = swap_rate(L, n)
        live = slice(PERIODS[n] + 1, None)
        dt = TIMES[n + 1] - TIMES[n]
        sigma = q[live] * vol.g(GRID[live][:-1] - (TIMES[n] + TIMES[n + 1]) / 2)
        shock = z[:, n] @ E[live].T * sigma * np.sqrt(dt) - sigma ** 2 / 2 * dt
        drift = _drift(L[:, live], ACCRUAL[live], sigma, E[live])
        predicted = L[:, live] * np.exp(drift * dt + shock)
        drift = (drift + _drift(predicted, ACCRUAL[live], sigma, E[live])) / 2
        L[:, live] *= np.exp(drift * dt + shock)

        k = PERIODS[n + 1]
        if k > PERIODS[n]:
            log_account += np.log1p(ACCRUAL[k - 1] * L[:, k - 1])
        elapsed = (PAYMENTS[n] - GRID[k]) / ACCRUAL[k]
        D[:, n] = np.exp(-log_account - elapsed * np.log1p(ACCRUAL[k] * L[:, k]))
    return D, S
