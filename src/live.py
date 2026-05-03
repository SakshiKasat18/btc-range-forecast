"""
live.py — Phase 7: Live Prediction
Fetches the latest BTC data and returns a real-time 95% prediction interval.
Reuses the exact same pipeline as the backtest — no special-casing.
"""

import numpy as np

from src.data import fetch_btc_hourly
from src.features import compute_log_returns, compute_rolling_volatility
from src.model import simulate_gbm_next_price
from src.predict import compute_prediction_interval

VOL_WINDOW = 24   # must match the window used in backtest


def get_live_prediction(n_sims: int = 10_000) -> dict:
    """
    Fetch live BTC data and produce a 95% next-hour prediction interval.

    Returns
    -------
    dict with keys:
        current_price  — latest closed bar's price
        lower          — 2.5th percentile of simulated next prices
        upper          — 97.5th percentile of simulated next prices
        sigma          — rolling volatility used (last 24-bar std of log returns)
        mu             — drift used (mean of last 24 log returns)
    """
    # Fetch 500 bars — more than enough history for a stable vol estimate
    df = fetch_btc_hourly(limit=500)

    returns = compute_log_returns(df)
    vol     = compute_rolling_volatility(returns, window=VOL_WINDOW)

    current_price = df["close"].iloc[-1]
    mu            = returns.dropna().tail(VOL_WINDOW).mean()
    sigma         = vol.dropna().iloc[-1]

    sims          = simulate_gbm_next_price(current_price, mu, sigma, n_sims)
    lower, upper  = compute_prediction_interval(sims)

    return {
        "current_price" : round(current_price, 2),
        "lower"         : round(lower, 2),
        "upper"         : round(upper, 2),
        "sigma"         : round(sigma, 6),
        "mu"            : round(mu, 6),
    }
