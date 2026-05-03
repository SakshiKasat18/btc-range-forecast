"""
backtest.py — Phase 5: Rolling Backtest
Runs a no-peek rolling backtest over historical BTCUSDT data.

At each step i, only data BEFORE bar i is used to predict bar i.
Bar i's actual close is revealed only to check the prediction — never as input.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.features import compute_log_returns, compute_rolling_volatility
from src.model import simulate_gbm_next_price
from src.predict import compute_prediction_interval


# Minimum bars of history needed before making a first prediction.
# Window=24 for vol + a buffer of returns before the window fills.
MIN_HISTORY = 50


def run_backtest(df: pd.DataFrame, vol_window: int = 24, n_sims: int = 10_000) -> list[dict]:
    """
    Run a rolling no-peek backtest over historical BTC hourly data.

    For each bar i (starting at MIN_HISTORY), predicts bar i using only
    data from bars 0 to i-1. Never touches bar i until the prediction is made.

    Parameters
    ----------
    df : pd.DataFrame
        Full historical data with columns [timestamp, close].
        Sorted ascending. No missing bars.
    vol_window : int
        Rolling volatility window in bars. Default: 24 (one day of hourly data).
    n_sims : int
        Number of Monte Carlo simulations per step. Default: 10,000.

    Returns
    -------
    list[dict]
        One record per predicted bar, containing:
        timestamp, lower, upper, actual, covered, width, winkler
    """
    records = []

    for i in tqdm(range(MIN_HISTORY, len(df)), desc="Backtesting"):

        # ── STRICT BOUNDARY ───────────────────────────────────────────────────
        # Everything to the LEFT of index i. Bar i does NOT exist here yet.
        past_data = df.iloc[:i]
        # ──────────────────────────────────────────────────────────────────────

        # Compute returns and volatility from past data only
        returns = compute_log_returns(past_data)
        vol     = compute_rolling_volatility(returns, window=vol_window)

        # Skip if volatility window hasn't filled yet (extra safety)
        if vol.isna().all():
            continue

        # Model inputs — all from past_data, none from bar i
        current_price = past_data["close"].iloc[-1]   # close of bar i-1
        mu            = returns.dropna().tail(vol_window).mean()
        sigma         = vol.dropna().iloc[-1]

        # Simulate and extract interval
        sims          = simulate_gbm_next_price(current_price, mu, sigma, n_sims)
        lower, upper  = compute_prediction_interval(sims)

        # ── REVEAL ACTUAL ─────────────────────────────────────────────────────
        # Only NOW do we look at bar i — to check the prediction, not make it.
        actual = df["close"].iloc[i]
        # ──────────────────────────────────────────────────────────────────────

        covered = int(lower <= actual <= upper)
        width   = upper - lower
        alpha   = 0.05

        # Winkler score: width + penalty if actual falls outside interval
        if actual < lower:
            winkler = width + (2 / alpha) * (lower - actual)
        elif actual > upper:
            winkler = width + (2 / alpha) * (actual - upper)
        else:
            winkler = width

        records.append({
            "timestamp" : df["timestamp"].iloc[i].isoformat(),
            "lower"     : round(lower, 2),
            "upper"     : round(upper, 2),
            "actual"    : round(actual, 2),
            "covered"   : covered,
            "width"     : round(width, 2),
            "winkler"   : round(winkler, 2),
        })

    return records
