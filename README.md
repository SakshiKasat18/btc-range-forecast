# BTC Next-Hour Range Forecast

A web dashboard built with Python and Streamlit that predicts the 95% price range of Bitcoin for the next hour using live Binance data.

---

## 🚀 Features

- Live data fetching from Binance API
- 95% prediction interval generation
- Volatility regime classification
- Automated 30-day backtesting system
- Interactive web dashboard

---

## 🧠 Model Explanation

The model uses **Geometric Brownian Motion (GBM)** to simulate 10,000 possible price paths for the next hour.

To better capture extreme movements in crypto markets, it uses a **Student-t distribution (df = 4)** instead of a normal distribution, allowing for heavier tails and more realistic volatility behavior.

---

## ⚙️ How to Run

1. Clone the repository and navigate to the project folder
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit app:

```bash
streamlit run app.py
```

---

## 📁 Folder Structure

```
btc-range-forecast/
├── app.py             # Main Streamlit dashboard
├── src/               # Core logic and model code
│   ├── data.py        # Data fetching
│   ├── features.py    # Returns & volatility calculations
│   ├── model.py       # GBM simulation logic
│   ├── predict.py     # Prediction interval generation
│   ├── live.py        # Live forecasting pipeline
│   └── evaluate.py    # Backtesting metrics
├── data/              # Stored backtest results
└── requirements.txt   # Dependencies
```

---

## 📝 Notes

- UI is optimized for dark mode to maintain visual clarity and contrast
- This is a learning project built to practice data science, modeling, and dashboard development
- Not financial advice — do not use this model for real trading

---

## 📌 About

Probabilistic Bitcoin price forecasting using GBM simulations — predicts a 95% range for the next hour with live data and backtesting.

---

## 🌐 Live App

[https://btc-range-forecast.streamlit.app/](https://btc-range-forecast.streamlit.app/)
