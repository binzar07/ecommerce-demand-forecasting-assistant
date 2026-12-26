"""
AI-Powered E-Commerce Demand Forecasting & Arbitrage Assistant (Prototype)
Tracks historical price, review, and sales-rank time series, forecasts
next-day demand using scikit-learn, and ranks product opportunities.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def generate_product_timeseries(days: int = 90, seed: int = 42) -> pd.DataFrame:
    """Simulates daily marketplace time-series (price, sales rank, reviews, demand)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    catalog = [
        {"sku": "SKU-101", "name": "Collagen Eye Patches", "base_price": 12.99, "cost": 3.50, "base_demand": 42, "competition": 0.35},
        {"sku": "SKU-102", "name": "Argan Hair Mask", "base_price": 16.99, "cost": 5.20, "base_demand": 28, "competition": 0.55},
        {"sku": "SKU-103", "name": "Overnight Wrapping Mask", "base_price": 15.50, "cost": 4.10, "base_demand": 35, "competition": 0.40},
    ]

    rows = []
    for item in catalog:
        for i, date in enumerate(dates):
            seasonal = 1.0 + 0.25 * np.sin(2 * np.pi * i / 30.0)
            price = round(item["base_price"] + rng.normal(0, 0.35), 2)
            demand = max(5, int(item["base_demand"] * seasonal + rng.normal(0, 4)))
            sales_rank = max(50, int(10000 / (demand + 1) + rng.normal(0, 15)))
            reviews = 120 + i * 2 + int(rng.integers(0, 4))
            rows.append({
                "date": date,
                "sku": item["sku"],
                "name": item["name"],
                "price_usd": price,
                "unit_cost_usd": item["cost"],
                "competition_idx": item["competition"],
                "sales_rank": sales_rank,
                "review_count": reviews,
                "daily_units_sold": demand,
            })
    return pd.DataFrame(rows)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates leakage-free lag and rolling features per SKU."""
    out = df.sort_values(["sku", "date"]).copy()
    grp = out.groupby("sku")["daily_units_sold"]
    out["lag_1"] = grp.shift(1)
    out["lag_7"] = grp.shift(7)
    out["rolling_7"] = grp.shift(1).rolling(7).mean().reset_index(level=0, drop=True)
    out["margin_usd"] = out["price_usd"] * 0.85 - out["unit_cost_usd"]
    return out.dropna().reset_index(drop=True)


def main():
    raw_df = generate_product_timeseries(days=90)
    data = engineer_features(raw_df)

    feature_cols = ["price_usd", "sales_rank", "review_count", "competition_idx", "lag_1", "lag_7", "rolling_7"]

    # Chronological split: last 14 days for testing
    cutoff = data["date"].max() - pd.Timedelta(days=13)
    train_df = data[data["date"] < cutoff]
    test_df = data[data["date"] >= cutoff].copy()

    X_train, y_train = train_df[feature_cols], train_df["daily_units_sold"]
    X_test, y_test = test_df[feature_cols], test_df["daily_units_sold"]

    # Baseline: Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)

    # Model: Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)

    print("=== Demand Forecast Evaluation (Last 14 Days) ===")
    print(f"Linear Regression  -> MAE: {mean_absolute_error(y_test, lr_preds):.2f} | RMSE: {root_mean_squared_error(y_test, lr_preds):.2f}")
    print(f"Random Forest      -> MAE: {mean_absolute_error(y_test, rf_preds):.2f} | RMSE: {root_mean_squared_error(y_test, rf_preds):.2f}")

    # Rank product opportunities using predicted demand, margin, and competition
    test_df["predicted_demand"] = rf_preds
    summary = (
        test_df.groupby(["sku", "name"], as_index=False)
        .agg(
            avg_pred_demand=("predicted_demand", "mean"),
            avg_margin_usd=("margin_usd", "mean"),
            competition=("competition_idx", "first"),
        )
    )
    summary["opportunity_score"] = (
        summary["avg_pred_demand"] * summary["avg_margin_usd"] * (1.0 - summary["competition"])
    ).round(2)

    print("\n=== Ranked Product Arbitrage Opportunities ===")
    print(summary.sort_values("opportunity_score", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
    
