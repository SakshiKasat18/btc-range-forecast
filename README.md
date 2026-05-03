# BTC Next-Hour Range Forecast

A web dashboard built with Python and Streamlit that predicts the 95% price range of Bitcoin for the next hour using live Binance data.

## Features

- Live data fetching from Binance API
- 95% prediction interval generation
- Volatility regime classification
- Automated 30-day backtesting system
- Web dashboard with interactive charts

## Model Explanation

The project uses a model called Geometric Brownian Motion to simulate 10,000 possible price paths for the next hour. To account for sudden price spikes common in crypto markets, it uses a Student-t distribution with 4 degrees of freedom instead of a normal distribution.

## How to Run

1. Clone the repository and navigate to the project folder.
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the dashboard using streamlit:
   ```bash
   streamlit run app.py
   ```

## Folder Structure

```text
btc-range-forecast/
├── app.py             # Main Streamlit dashboard script
├── src/               # Core logic and model code
│   ├── data.py        # Data fetching scripts
│   ├── features.py    # Log returns and volatility calculations
│   ├── model.py       # Geometric Brownian Motion logic
│   ├── predict.py     # Interval generation
│   ├── live.py        # Live forecasting pipeline
│   └── evaluate.py    # Backtest metrics calculation
├── data/              # Stores backtest results
└── requirements.txt   # Python dependencies
```

## Notes

This is a learning project built to practice data science, modeling, and building Python dashboards. It is not financial advice. Do not use this model to trade real money.
