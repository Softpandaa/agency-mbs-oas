"""Joint calibration to futures option and swaption volatilities."""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from config import (ABCD_BOUNDS, ABCD_START, CORR_MATURITIES, CORR_WEIGHT, CURVE_END, DATA,
                    FUTURES_WEIGHT, LOADING_BOUNDS, LOADING_STARTS, LOG_Q_BOUND,
                    MAX_EVALUATIONS, PRIOR, PRIOR_WEIGHT, Q_KNOTS, Q_UNIT, SIGN_WEIGHT,
                    SMOOTH_WEIGHT, TOLERANCE)
from curve import GRID
from lmm import Volatility, futures_vol, swaption_vol


def swaptions():
    """Swaption quotes that end within the curve."""
    quotes = pd.read_csv(DATA / "swaption_vols.csv")
    return quotes[quotes.expiry + quotes.tenor <= CURVE_END].reset_index(drop=True)


def historical_correlation():
    """Correlation of daily changes in the forward rates at CORR_MATURITIES."""
    history = pd.read_csv(DATA / "historical_forwards.csv", index_col=0)
    return history.diff().corr().loc[[f"{T:g}Y" for T in CORR_MATURITIES],
                                     [f"{T:g}Y" for T in CORR_MATURITIES]].to_numpy()


def _unpack(x):
    return x[:4], np.insert(x[4:10], Q_UNIT, 0), x[10:]


def fit(P, options):
    """Calibrated volatility, and the market and model volatilities of both markets."""
    quotes = swaptions()
    pairs = np.triu_indices(len(CORR_MATURITIES), k=1)
    history = historical_correlation()[pairs]

    def model(vol):
        return (np.array([swaption_vol(expiry, tenor, P, vol)
                          for expiry, tenor in zip(quotes.expiry, quotes.tenor)]),
                futures_vol(options, vol))

    def residuals(x):
        abcd, log_q, log_loading = _unpack(x)
        vol = Volatility(abcd, log_q, log_loading)
        swaption, future = model(vol)
        E = vol.loadings(CORR_MATURITIES)
        return np.concatenate([
            swaption - quotes.vol_bp,
            FUTURES_WEIGHT * (future - options.vol_bp),
            SMOOTH_WEIGHT * np.diff(np.diff(log_q) / np.diff(Q_KNOTS)),
            SIGN_WEIGHT * np.minimum(vol.g(GRID), 0),
            PRIOR_WEIGHT * (log_loading - np.log(PRIOR)),
            CORR_WEIGHT * ((E @ E.T)[pairs] - history) / np.sqrt(len(history))])

    bounds = [np.concatenate([abcd, np.full(6, sign * LOG_Q_BOUND), np.log(loading)])
              for abcd, sign, loading in zip(ABCD_BOUNDS, (-1, 1), LOADING_BOUNDS)]
    fits = [least_squares(residuals, np.concatenate([ABCD_START, np.zeros(6), np.log(start)]),
                          bounds=bounds, max_nfev=MAX_EVALUATIONS, ftol=TOLERANCE,
                          xtol=TOLERANCE, gtol=TOLERANCE) for start in LOADING_STARTS]
    vol = Volatility(*_unpack(min(fits, key=lambda f: f.cost).x))
    swaption, future = model(vol)
    return vol, quotes.assign(model_bp=swaption), options.assign(model_bp=future)
