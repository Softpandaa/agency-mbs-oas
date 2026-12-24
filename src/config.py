"""Paths and parameters, each declared here once."""

from datetime import date
from pathlib import Path

# Paths -----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURE = ROOT / "latex" / "key_rate_dv01.png"

# Dates, months ---------------------------------------------------------------
VALUATION = date(2026, 8, 31)
PERIOD = 3              # forward rate tenor
SWAP_PERIOD = 12        # fixed payments of every swap
HORIZON = 600           # end of the forward rate grid
DAY_COUNT = 365 / 360   # ACT/360 accrual per ACT/365 year

# Extension beyond the last curve node ----------------------------------------
CURVE_END = 30          # years
LAST_FORWARD = 0.5      # years before CURVE_END that set the starting forward
LONG_FORWARD = 1.0      # years before CURVE_END that set the long-run forward
DECAY = 1.0             # years, for the forward rate and ln q

# Calibration -----------------------------------------------------------------
Q_KNOTS = (0.25, 1, 2, 5, 10, 20, 30)
Q_UNIT = 3              # index of the knot where q = 1
FUTURES_WEIGHT = 2.0
SMOOTH_WEIGHT = 20 * 0.02 ** 0.5
SIGN_WEIGHT = 100.0     # penalty on g < 0
CORR_WEIGHT = 60.0      # bp per unit of correlation error
CORR_MATURITIES = (10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 29.5)
PRIOR_WEIGHT = 0.05
PRIOR = (3, 3, 5, 10)   # alpha_2, alpha_3, tau_2, tau_3
ABCD_START = (0.01, 0.27, 1.37, 0.18)
LOADING_STARTS = ((2, 2, 2, 2), (4.4, 1.8, 3.5, 5.4), (10, 10, 6, 10))
ABCD_BOUNDS = ((-2, -3, 0.02, 0), (2, 5, 5, 1))
LOG_Q_BOUND = 1.9
LOADING_BOUNDS = ((0.03, 0.03, 0.25, 0.25), (40, 40, 50, 50))
MAX_EVALUATIONS = 230
TOLERANCE = 5e-9

# Pass-through ----------------------------------------------------------------
PRINCIPAL = 100.0
TERM = 360              # months
DELAY = 25              # days from month end to payment
NOTE_RATE = 0.0725
COUPON = 0.06
PRICE = 100.0

# Prepayment ------------------------------------------------------------------
MORTGAGE_SPREAD = 0.025  # over the ten-year swap rate
REFINANCE_TENOR = 120    # months
RAMP = 30                # months of seasoning
CPR_TURNOVER = 0.051
CPR_MAX = 0.412
INCENTIVE_MID = 0.00457
STEEPNESS = 200.7
BURNOUT = 8.12

# Monte Carlo -----------------------------------------------------------------
PAIRS = 2048            # antithetic
SEED = 20261116

# Interest rate risk ----------------------------------------------------------
KEY_RATES = (0.5, 1, 2, 3, 5, 7, 10, 15, 20, 25, 30)
DV01_SHIFT = 0.0001
CONVEXITY_SHIFT = 0.0025
