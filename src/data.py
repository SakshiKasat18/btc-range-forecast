"""
data.py — Phase 1: Data Ingestion
Fetches BTCUSDT 1-hour closed candles from Binance public API.
"""

import requests
import pandas as pd


BINANCE_URL = "https://data-api.binance.vision/api/v3/klines"

# Column names exactly as Binance documents them
_KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "num_trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]


def fetch_btc_hourly(limit: int = 720) -> pd.DataFrame:
    """
    Fetch BTCUSDT 1-hour closed candles from Binance Vision API.

    Parameters
    ----------
    limit : int
        Number of candles to request (max 1000). Defaults to 720 (~30 days).

    Returns
    -------
    pd.DataFrame
        Columns: [timestamp (datetime, UTC), close (float)]
        Sorted ascending. Last (open/incomplete) candle is dropped.

    Raises
    ------
    requests.HTTPError
        If the API returns a non-200 status code.
    """
    if limit > 1000:
        raise ValueError("Binance hard-caps limit at 1000. Use limit <= 1000.")

    params = {
        "symbol": "BTCUSDT",
        "interval": "1h",
        "limit": limit,
    }

    response = requests.get(BINANCE_URL, params=params, timeout=10)
    response.raise_for_status()

    raw = response.json()

    # Parse into DataFrame using known column schema
    df = pd.DataFrame(raw, columns=_KLINE_COLUMNS)

    # Keep only the two columns we need
    df = df[["open_time", "close"]].copy()
    df.columns = ["timestamp", "close"]

    # Convert types
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["close"] = df["close"].astype(float)

    # Defensive cleanup
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.drop_duplicates(subset="timestamp")

    # Always drop the last row — it is the currently open (incomplete) candle
    df = df.iloc[:-1].reset_index(drop=True)

    return df
