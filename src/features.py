"""
features.py — Phase 2: Feature Engineering
Computes log returns and rolling volatility from price data.
"""

import numpy as np
import pandas as pd


def compute_log_returns(df: pd.DataFrame) -> pd.Series:
    """
    Compute hourly log returns from closing prices.

    Log return at time t = log(close_t / close_{t-1})

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a 'close' column (float, sorted ascending).

    Returns
    -------
    pd.Series
        Log returns, same index as df. First value is NaN (no previous bar).
    """
    return np.log(df["close"] / df["close"].shift(1))


def compute_rolling_volatility(returns: pd.Series, window: int = 24) -> pd.Series:
    """
    Compute rolling standard deviation of log returns.

    At each position t, uses only the previous `window` returns — no future data.
    The first (window - 1) values will be NaN (insufficient history).

    Parameters
    ----------
    returns : pd.Series
        Log returns (from compute_log_returns).
    window : int
        Number of past bars to include. Default: 24 (one full day of hourly data).

    Returns
    -------
    pd.Series
        Rolling volatility (std of log returns), same index as returns.
    """
    return returns.rolling(window=window, min_periods=window).std()
