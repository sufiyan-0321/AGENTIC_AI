"""ml_only_run.py - 30-day simulation using RandomForest + weekly human reorders."""
import os
import random
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ITEMS = {"Sugar": 12, "Rice": 15, "Cooking Oil": 8, "Dal": 10, "Tea": 9}
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def train_models(sales_csv=None):
    if sales_csv is None:
        sales_csv = os.path.join(BASE_DIR, "kirana_sales.csv")
    df = pd.read_csv(sales_csv).sort_values(["item", "day"])
    df["prev_7_day_mean"] = df.groupby("item")["units_sold"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )
    df["next_day_units"] = df.groupby("item")["units_sold"].shift(-1)
    df = df.dropna(subset=["prev_7_day_mean", "next_day_units"])
    models = {}
    for item, sub in df.groupby("item"):
        train = sub[sub["day"] <= 90]
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(train[["day_of_week", "prev_7_day_mean"]], train["next_day_units"])
        models[item] = model
    return models


def run_ml_only(models, initial_stock=40, lead_time=2, seed=42):
    random.seed(seed)
    stock = {item: initial_stock for item in ITEMS}
    pending = []
    history = {item: [base] * 7 for item, base in ITEMS.items()}
    logs = []

    for day in range(1, 31):
        pending = [(a, it, q) for (a, it, q) in pending if not (a == day and stock.__setitem__(it, stock[it] + q) is None)]
        dow = (day - 1) % 7
        for item, base in ITEMS.items():
            demand = base + random.randint(-2, 2)
            if dow >= 5:
                demand = int(round(demand * 1.3))
            if day == 12 and item == "Sugar":
                demand = base * 3
            demand = max(1, demand)

            sb = stock[item]
            stock[item] -= min(sb, demand)
            so = int(sb < demand)
            history[item].append(demand)
            fc = round(float(models[item].predict(pd.DataFrame([{"day_of_week": dow, "prev_7_day_mean": sum(history[item][-7:]) / 7.0}]))[0]), 2)
            logs.append({"day": day, "item": item, "action": "SELL", "order_qty": 0, "demand": demand, "forecast": fc, "stock_before": sb, "stock_after": stock[item], "stockout": so, "triggered_by": "human", "reason": "daily_sale"})

            if day % 7 == 0:
                pq = sum(q for _, it, q in pending if it == item)
                oq = max(0, int(round(fc * 7)) - (stock[item] + pq))
                if oq > 0:
                    pending.append((day + lead_time, item, oq))
                    logs.append({"day": day, "item": item, "action": "REORDER", "order_qty": oq, "demand": demand, "forecast": fc, "stock_before": stock[item], "stock_after": stock[item], "stockout": so, "triggered_by": "human", "reason": "weekly_human_reorder"})

    ml_df = pd.DataFrame(logs)
    ml_df.to_csv(os.path.join(BASE_DIR, "ml_only_log.csv"), index=False)
    agent_df = pd.read_csv(os.path.join(BASE_DIR, "agent_log.csv"))
    print(pd.DataFrame([
        {"System": "StockAgent", "Stock-Out Days": agent_df[agent_df["stockout"] == 1]["day"].nunique()},
        {"System": "ML-Only Weekly Human", "Stock-Out Days": ml_df[ml_df["stockout"] == 1]["day"].nunique()},
    ]).to_string(index=False))


if __name__ == "__main__":
    run_ml_only(train_models())
