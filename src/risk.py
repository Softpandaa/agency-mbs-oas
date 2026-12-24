"""Interest rate risk under shifts of the par swap rates at a fixed option-adjusted spread."""

import numpy as np
import pandas as pd

from config import CONVEXITY_SHIFT, DV01_SHIFT, KEY_RATES, PERIOD
from curve import LADDER, shifted
from lmm import simulate
from mortgage import annuity, cash_flows, mean_se, values
from prepayment import monthly_rate


def shapes():
    """Parallel shift, and the triangular shift at each key rate."""
    maturities = LADDER * PERIOD / 12
    tents = {f"{key:g}Y": np.interp(maturities, KEY_RATES, unit)
             for key, unit in zip(KEY_RATES, np.eye(len(KEY_RATES)))}
    return {"Parallel": np.ones(len(maturities)), **tents}


def revalue(P, vol, z, spread):
    """Path values of the annuity and the pass-through under the curve P."""
    D, S = simulate(P, vol, z)
    return {"Annuity": values(annuity(), D, spread),
            "Pass-through": values(cash_flows(monthly_rate(S)), D, spread)}


def dv01(P, vol, z, spread):
    """Parallel and key rate DV01 of both instruments, with standard errors."""
    rows = {}
    for name, shape in shapes().items():
        down, up = (revalue(shifted(P, h * shape), vol, z, spread)
                    for h in (-DV01_SHIFT, DV01_SHIFT))
        rows[name] = {(asset, stat): value for asset in down for stat, value in
                      zip(("DV01", "SE"), mean_se((down[asset] - up[asset]) / 2))}
    return pd.DataFrame.from_dict(rows, orient="index")


def convexity(P, vol, z, spread):
    """Effective convexity of both instruments, with standard errors."""
    down, base, up = (revalue(shifted(P, h), vol, z, spread)
                      for h in (-CONVEXITY_SHIFT, 0, CONVEXITY_SHIFT))
    return pd.DataFrame({asset: mean_se((down[asset] + up[asset] - 2 * base[asset])
                                        / (base[asset].mean() * CONVEXITY_SHIFT ** 2))
                         for asset in base}, index=["Convexity", "SE"]).T
