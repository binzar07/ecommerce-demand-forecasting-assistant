# Autonomous E-Commerce Demand Forecasting & Arbitrage Assistant (Python)

A reproducible Python & `scikit-learn` prototype inspired by my BSCS Final Year Project: **AI-Powered Autonomous E-Commerce Product Research & Arbitrage Assistant**.

It tracks historical **price**, **review count**, and **sales-rank time series**, forecasts upcoming **seasonal demand surges**, and ranks high-potential product opportunities using margin and competition metrics.

## What It Does
- Generates/ingests structured product time-series data (price, sales rank, review velocity, and estimated daily sales).
- Engineers lag features and rolling averages without future data leakage.
- Trains a `scikit-learn` **Random Forest Regressor** alongside a **Linear Regression** baseline to forecast next-day demand.
- Ranks candidate products with an opportunity score combining predicted demand, net margin, and competition level.

## How to Run
1. Install the required packages:
   `pip install -r requirements.txt`
2. Run the script:
   `python assistant.py`
