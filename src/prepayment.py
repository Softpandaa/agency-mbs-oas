"""Four-factor prepayment model."""

import numpy as np
from scipy.special import expit

from config import (BURNOUT, CPR_MAX, CPR_TURNOVER, INCENTIVE_MID, MORTGAGE_SPREAD,
                    NOTE_RATE, RAMP, STEEPNESS)


def monthly_rate(swap_rate):
    """Single monthly mortality on each path, from the refinancing swap rate."""
    incentive = NOTE_RATE - (swap_rate + MORTGAGE_SPREAD)
    seasoning = np.minimum(np.arange(1, swap_rate.shape[1] + 1) / RAMP, 1)
    burnout = np.exp(-BURNOUT * np.cumsum(np.maximum(incentive, 0) / 12, axis=1))
    refinancing = CPR_MAX * expit(STEEPNESS * (incentive - INCENTIVE_MID))
    cpr = seasoning * (CPR_TURNOVER + burnout * refinancing)
    return 1 - (1 - cpr) ** (1 / 12)
