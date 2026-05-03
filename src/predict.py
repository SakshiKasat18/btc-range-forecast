"""
predict.py — Phase 4: Prediction Range
Converts simulated prices into a 95% prediction interval.
"""

import numpy as np


def compute_prediction_interval(simulated_prices: np.ndarray) -> tuple[float, float]:
    """
    Compute the 95% prediction interval from simulated next-hour prices.

    Reads the 2.5th and 97.5th percentiles of the simulation output.
    This captures the middle 95% of all simulated outcomes.

    Parameters
    ----------
    simulated_prices : np.ndarray
        Array of simulated next-hour prices (from simulate_gbm_next_price).

    Returns
    -------
    tuple[float, float]
        (lower, upper) — the 95% prediction interval bounds.
    """
    lower = np.percentile(simulated_prices, 2.5)
    upper = np.percentile(simulated_prices, 97.5)
    return lower, upper
