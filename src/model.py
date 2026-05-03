"""
model.py — Phase 3: GBM Simulation Engine
Simulates possible next-hour BTC prices using Geometric Brownian Motion
with Student-t distributed random shocks (fat tails).
"""

import numpy as np


def simulate_gbm_next_price(
    current_price: float,
    mu: float,
    sigma: float,
    n_simulations: int = 10_000,
    df: int = 4,
) -> np.ndarray:
    """
    Simulate next-hour BTC prices using one-step Geometric Brownian Motion.

    Formula:
        next_price = current_price * exp((mu - 0.5 * sigma^2) + sigma * Z)

    where Z is a Student-t draw normalized to unit variance:
        Z = t_draw / sqrt(df / (df - 2))

    Parameters
    ----------
    current_price : float
        Most recent closed BTC price (S0).
    mu : float
        Mean hourly log return (drift), estimated from recent history.
    sigma : float
        Hourly volatility (std of log returns), estimated from recent history.
    n_simulations : int
        Number of Monte Carlo paths to simulate. Default: 10,000.
    df : int
        Degrees of freedom for the Student-t distribution.
        Lower = fatter tails. Must be > 2. Default: 4.

    Returns
    -------
    np.ndarray
        Array of shape (n_simulations,) with simulated next-hour prices.
    """
    if df <= 2:
        raise ValueError("df must be > 2 for variance to be defined.")
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")

    # Sample raw t-distributed shocks
    t_draws = np.random.standard_t(df=df, size=n_simulations)

    # Normalize to unit variance: Var(t) = df/(df-2), so divide by its std
    Z = t_draws / np.sqrt(df / (df - 2))

    # One-step GBM
    log_shock = (mu - 0.5 * sigma ** 2) + sigma * Z
    next_prices = current_price * np.exp(log_shock)

    return next_prices
