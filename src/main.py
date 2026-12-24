"""Single entry point: prints every table of the report and writes its figure."""

import numpy as np
import pandas as pd

import curve
import plots
import risk
from calibration import fit
from config import KEY_RATES, PAIRS, SEED, TERM
from lmm import simulate
from mortgage import (PAYMENTS, annuity, cash_flows, mean_se, option_adjusted_spread,
                      values)
from options import futures_vols
from prepayment import monthly_rate


def rmse(table):
    return np.sqrt(np.mean((table.model_bp - table.vol_bp) ** 2))


if __name__ == "__main__":
    P = curve.load()
    vol, swaptions, futures = fit(P, futures_vols(P))
    print(f"Calibration RMSE, bp: swaptions {rmse(swaptions):.2f}, "
          f"futures options {rmse(futures):.2f}")
    print(swaptions.assign(error=swaptions.model_bp - swaptions.vol_bp)
          .pivot(index="expiry", columns="tenor", values=["vol_bp", "error"]).round(1))

    z = np.random.default_rng(SEED).standard_normal((PAIRS, TERM, 3))
    D, S = simulate(P, vol, z)
    exact = (annuity() * curve.discount(PAYMENTS, P)).sum()
    print("Annuity value: simulated {:.2f} ({:.2f}), ".format(*mean_se(values(annuity(), D, 0)))
          + f"exact {exact:.2f}")

    spread, se = option_adjusted_spread(cash_flows(monthly_rate(S)), D)
    print(f"OAS, bp: {1e4 * spread:.1f} ({1e4 * se:.1f})")

    dv01 = risk.dv01(P, vol, z, spread)
    print(dv01.to_string(float_format="{:.4f}".format))
    key = dv01.xs("DV01", axis=1, level=1).drop("Parallel")
    shares = key.groupby(pd.cut(KEY_RATES, (0, 7, 15, 30)), observed=True).sum() / key.sum()
    print("Share of the key rate DV01s, %")
    print((100 * shares).round(1))
    plots.key_rate_dv01(key)
    print(risk.convexity(P, vol, z, spread).to_string(float_format="{:.1f}".format))
