"""At-the-money normal volatilities of three-month SOFR futures options."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from config import DATA, VALUATION
from curve import discount


def implied_vol(premium, rate, strike, expiry, factor):
    """Normal volatility of a call on the rate, from the discounted Bachelier formula."""
    def error(vol):
        s = vol * np.sqrt(expiry)
        d = (rate - strike) / s
        return factor * ((rate - strike) * norm.cdf(d) + s * norm.pdf(d)) - premium
    return brentq(error, 1e-8, 10, xtol=1e-14)


def futures_vols(P):
    """Expiry, reset, futures rate and at-the-money volatility (bp) of each contract."""
    quotes = pd.read_csv(DATA / "futures_options.csv", parse_dates=["expiry", "reset"])
    rows = []
    for _, q in quotes.groupby("contract", sort=False):
        expiry, reset = ((q[c].iloc[0] - pd.Timestamp(VALUATION)).days / 365
                         for c in ("expiry", "reset"))
        rate = 100 - q.futures_price.iloc[0]
        strikes = 100 - q.strike    # a put on the price is a call on the rate
        factor = discount(expiry, P)
        vols = [implied_vol(premium, rate, strike, expiry, factor)
                for premium, strike in zip(q.put_premium, strikes)]
        rows.append((expiry, reset, rate / 100, 100 * np.interp(rate, strikes, vols)))
    return pd.DataFrame(rows, columns=["expiry", "reset", "rate", "vol_bp"])
