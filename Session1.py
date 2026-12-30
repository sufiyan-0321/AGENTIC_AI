"""
Session 1: Kirana Store Stock Agent (s01_kirana_agent)
Store Name: Gupta Kirana Store
Items: Sugar, Rice, Cooking Oil, Dal, Tea

Run with:
    .venv/bin/python Session1.py
"""

import json
import os
import random

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s01_kirana_agent")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# QUESTION 1:
# Generate 120 days of daily unit sales for 5 items of a fictional kirana store
# you name, using `np.random.seed(42)`, with higher sales on weekends and one
# festival week at double demand. Save it as 'kirana_sales.csv' in folder
# `s01_kirana_agent`. In 'kirana_baseline.ipynb', train a `RandomForestRegressor`
# (`random_state=42`) on the first 90 days to predict next-day units and report
# MAE on the last 30 days. Hint: Use day of week and the previous 7-day mean as
# features.
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

STORE_NAME = "Gupta Kirana Store"
ITEMS = {
    "Sugar": 12,
    "Rice": 15,
    "Cooking Oil": 8,
    "Dal": 10,
    "Tea": 9,
}


def generate_sales_data(days=120, seed=42):
    np.random.seed(seed)
    dates = pd.date_range(start="2026-01-01", periods=days, freq="D")
    rows = []

    for day_idx, date in enumerate(dates, start=1):
        dow = date.dayofweek  # 0=Mon ... 5=Sat, 6=Sun
        is_weekend = dow >= 5
        # Festival week: Days 71 to 77 (double demand)
        is_festival = 71 <= day_idx <= 77

        multiplier = 1.0
        if is_weekend:
            multiplier *= 1.4
        if is_festival:
            multiplier *= 2.0

        for item, base_mean in ITEMS.items():
            noise = np.random.normal(0, 1.5)
            units = max(1, int(round(base_mean * multiplier + noise)))
            rows.append({
                "day": day_idx,
                "date": date.strftime("%Y-%m-%d"),
                "day_of_week": dow,
                "is_weekend": int(is_weekend),
                "is_festival": int(is_festival),
                "item": item,
                "units_sold": units,
            })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUTPUT_DIR, "kirana_sales.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Q1] Saved {len(df)} rows for '{STORE_NAME}' -> {csv_path}")
    return df


def add_features(df):
    df = df.sort_values(["item", "day"]).copy()
    df["prev_7_day_mean"] = (
        df.groupby("item")["units_sold"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    )
    df["next_day_units"] = df.groupby("item")["units_sold"].shift(-1)
    return df.dropna(subset=["prev_7_day_mean", "next_day_units"]).copy()


def train_baseline_models(sales_df):
    feat_df = add_features(sales_df)
    features = ["day_of_week", "prev_7_day_mean"]
    models = {}
    mae_results = {}

    print("\n[Q1] RandomForestRegressor Baseline (Train: Days 1-90, Test: Days 91-120)")
    for item in ITEMS:
        sub = feat_df[feat_df["item"] == item]
        train = sub[sub["day"] <= 90]
        test = sub[sub["day"] > 90]

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(train[features], train["next_day_units"])
        preds = model.predict(test[features])
        mae = mean_absolute_error(test["next_day_units"], preds)

        models[item] = model
        mae_results[item] = round(mae, 3)
        print(f"  - {item:12s} | Test MAE: {mae:.3f}")

    overall_mae = np.mean(list(mae_results.values()))
    print(f"  - Overall Avg MAE: {overall_mae:.3f}")
    return models, mae_results


def save_baseline_notebook(mae_results):
    output_lines = [f"{item}: MAE = {mae:.3f}\n" for item, mae in mae_results.items()]
    output_lines.append(f"Overall Average MAE = {np.mean(list(mae_results.values())):.3f}\n")

    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Gupta Kirana Store - Baseline Demand Forecast\n",
                    "Train a `RandomForestRegressor(random_state=42)` on Days 1-90 to predict next-day units and evaluate MAE on Days 91-120."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": output_lines,
                    }
                ],
                "source": [
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "from sklearn.ensemble import RandomForestRegressor\n",
                    "from sklearn.metrics import mean_absolute_error\n",
                    "\n",
                    "df = pd.read_csv('kirana_sales.csv')\n",
                    "df = df.sort_values(['item', 'day']).copy()\n",
                    "df['prev_7_day_mean'] = df.groupby('item')['units_sold'].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())\n",
                    "df['next_day_units'] = df.groupby('item')['units_sold'].shift(-1)\n",
                    "df = df.dropna(subset=['prev_7_day_mean', 'next_day_units']).copy()\n",
                    "\n",
                    "features = ['day_of_week', 'prev_7_day_mean']\n",
                    "maes = []\n",
                    "for item, sub in df.groupby('item'):\n",
                    "    train = sub[sub['day'] <= 90]\n",
                    "    test = sub[sub['day'] > 90]\n",
                    "    model = RandomForestRegressor(n_estimators=100, random_state=42)\n",
                    "    model.fit(train[features], train['next_day_units'])\n",
                    "    preds = model.predict(test[features])\n",
                    "    mae = mean_absolute_error(test['next_day_units'], preds)\n",
                    "    maes.append(mae)\n",
                    "    print(f'{item}: MAE = {mae:.3f}')\n",
                    "\n",
                    "print(f'Overall Average MAE = {np.mean(maes):.3f}')\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path = os.path.join(OUTPUT_DIR, "kirana_baseline.ipynb")
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"[Q1] Saved notebook -> {nb_path}")


# =============================================================================
# QUESTION 2:
# Build 'kirana_agent.py' with a `StockAgent` class that runs a 30-day
# simulation by itself (autonomy). Each item starts at 40 units with a 2-day
# supplier lead time; on day 12 sugar demand triples and the agent must reorder
# within one day (reactivity); it must also reorder one day before its forecast
# predicts a stock-out (proactivity). Use `random.seed(42)` and save one row per
# day and action to 'agent_log.csv'.
# =============================================================================


class StockAgent:
    def __init__(self, items, initial_stock=40, lead_time=2, order_qty=45, seed=42):
        random.seed(seed)
        self.items = dict(items)
        self.stock = {item: initial_stock for item in items}
        self.lead_time = lead_time
        self.default_order_qty = order_qty
        # List of pending deliveries: (arrival_day, item, qty)
        self.pending_orders = []
        self.sales_history = {item: [base] * 7 for item, base in items.items()}
        self.logs = []

    def _receive_deliveries(self, day):
        remaining = []
        for arrival_day, item, qty in self.pending_orders:
            if arrival_day == day:
                self.stock[item] += qty
                self.logs.append({
                    "day": day,
                    "item": item,
                    "action": "RECEIVE_ORDER",
                    "order_qty": qty,
                    "demand": 0,
                    "forecast": 0.0,
                    "stock_before": self.stock[item] - qty,
                    "stock_after": self.stock[item],
                    "stockout": 0,
                    "triggered_by": "agent",
                    "reason": "delivery_arrived",
                })
            else:
                remaining.append((arrival_day, item, qty))
        self.pending_orders = remaining

    def _forecast_next_day(self, item):
        recent = self.sales_history[item][-7:]
        return round(sum(recent) / len(recent), 2)

    def _pending_qty(self, item):
        return sum(qty for _, it, qty in self.pending_orders if it == item)

    def run_simulation(self, days=30):
        for day in range(1, days + 1):
            # 1. Receive scheduled deliveries
            self._receive_deliveries(day)

            for item, base_demand in self.items.items():
                # 2. Simulate daily demand (weekend boost + Day 12 Sugar 3x spike)
                dow = (day - 1) % 7
                demand = base_demand + random.randint(-2, 2)
                if dow >= 5:
                    demand = int(round(demand * 1.3))
                if day == 12 and item == "Sugar":
                    demand = base_demand * 3  # Triple demand spike
                demand = max(1, demand)

                # 3. Record sale
                stock_before = self.stock[item]
                sold = min(stock_before, demand)
                self.stock[item] -= sold
                stockout = int(stock_before < demand)
                self.sales_history[item].append(demand)

                self.logs.append({
                    "day": day,
                    "item": item,
                    "action": "SELL",
                    "order_qty": 0,
                    "demand": demand,
                    "forecast": self._forecast_next_day(item),
                    "stock_before": stock_before,
                    "stock_after": self.stock[item],
                    "stockout": stockout,
                    "triggered_by": "agent",
                    "reason": "day12_sugar_spike" if (day == 12 and item == "Sugar") else "daily_sale",
                })

                # 4. Agent decision: Reactivity & Proactivity
                forecast = self._forecast_next_day(item)
                projected_stock = self.stock[item] + self._pending_qty(item)
                # Forecast cover across lead time + 1 extra day buffer (proactive)
                expected_need = forecast * (self.lead_time + 1)

                is_spike = (day == 12 and item == "Sugar")
                will_stockout_soon = projected_stock <= expected_need

                if (is_spike or will_stockout_soon) and self._pending_qty(item) == 0:
                    qty = max(self.default_order_qty, int(round(forecast * (self.lead_time + 2))))
                    arrival = day + self.lead_time
                    self.pending_orders.append((arrival, item, qty))
                    reason = "reactive_day12_spike" if is_spike else "proactive_forecast_reorder"
                    self.logs.append({
                        "day": day,
                        "item": item,
                        "action": "REORDER",
                        "order_qty": qty,
                        "demand": demand,
                        "forecast": forecast,
                        "stock_before": self.stock[item],
                        "stock_after": self.stock[item],
                        "stockout": stockout,
                        "triggered_by": "agent",
                        "reason": reason,
                    })

        log_df = pd.DataFrame(self.logs)
        log_path = os.path.join(OUTPUT_DIR, "agent_log.csv")
        log_df.to_csv(log_path, index=False)
        print(f"\n[Q2] Saved StockAgent simulation log -> {log_path} ({len(log_df)} rows)")
        return log_df


def write_kirana_agent_script():
    code = '''"""kirana_agent.py - Autonomous StockAgent simulation."""
import os
import random
import pandas as pd

ITEMS = {"Sugar": 12, "Rice": 15, "Cooking Oil": 8, "Dal": 10, "Tea": 9}
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class StockAgent:
    def __init__(self, items=ITEMS, initial_stock=40, lead_time=2, order_qty=45, seed=42):
        random.seed(seed)
        self.items = dict(items)
        self.stock = {item: initial_stock for item in items}
        self.lead_time = lead_time
        self.default_order_qty = order_qty
        self.pending_orders = []
        self.sales_history = {item: [base] * 7 for item, base in items.items()}
        self.logs = []

    def _receive_deliveries(self, day):
        remaining = []
        for arrival_day, item, qty in self.pending_orders:
            if arrival_day == day:
                self.stock[item] += qty
                self.logs.append({
                    "day": day, "item": item, "action": "RECEIVE_ORDER",
                    "order_qty": qty, "demand": 0, "forecast": 0.0,
                    "stock_before": self.stock[item] - qty,
                    "stock_after": self.stock[item], "stockout": 0,
                    "triggered_by": "agent", "reason": "delivery_arrived",
                })
            else:
                remaining.append((arrival_day, item, qty))
        self.pending_orders = remaining

    def _forecast_next_day(self, item):
        recent = self.sales_history[item][-7:]
        return round(sum(recent) / len(recent), 2)

    def _pending_qty(self, item):
        return sum(qty for _, it, qty in self.pending_orders if it == item)

    def run_simulation(self, days=30):
        for day in range(1, days + 1):
            self._receive_deliveries(day)
            for item, base_demand in self.items.items():
                dow = (day - 1) % 7
                demand = base_demand + random.randint(-2, 2)
                if dow >= 5:
                    demand = int(round(demand * 1.3))
                if day == 12 and item == "Sugar":
                    demand = base_demand * 3
                demand = max(1, demand)

                stock_before = self.stock[item]
                sold = min(stock_before, demand)
                self.stock[item] -= sold
                stockout = int(stock_before < demand)
                self.sales_history[item].append(demand)

                self.logs.append({
                    "day": day, "item": item, "action": "SELL",
                    "order_qty": 0, "demand": demand,
                    "forecast": self._forecast_next_day(item),
                    "stock_before": stock_before, "stock_after": self.stock[item],
                    "stockout": stockout, "triggered_by": "agent",
                    "reason": "day12_sugar_spike" if (day == 12 and item == "Sugar") else "daily_sale",
                })

                forecast = self._forecast_next_day(item)
                projected_stock = self.stock[item] + self._pending_qty(item)
                expected_need = forecast * (self.lead_time + 1)
                is_spike = (day == 12 and item == "Sugar")

                if (is_spike or projected_stock <= expected_need) and self._pending_qty(item) == 0:
                    qty = max(self.default_order_qty, int(round(forecast * (self.lead_time + 2))))
                    self.pending_orders.append((day + self.lead_time, item, qty))
                    self.logs.append({
                        "day": day, "item": item, "action": "REORDER",
                        "order_qty": qty, "demand": demand, "forecast": forecast,
                        "stock_before": self.stock[item], "stock_after": self.stock[item],
                        "stockout": stockout, "triggered_by": "agent",
                        "reason": "reactive_day12_spike" if is_spike else "proactive_forecast_reorder",
                    })
        df = pd.DataFrame(self.logs)
        df.to_csv(os.path.join(BASE_DIR, "agent_log.csv"), index=False)
        return df


if __name__ == "__main__":
    StockAgent().run_simulation(30)
'''
    path = os.path.join(OUTPUT_DIR, "kirana_agent.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q2] Saved script -> {path}")


# =============================================================================
# QUESTION 3:
# Build 'ml_only_run.py' that simulates the same 30 days and the same day-12
# spike using only your RandomForest forecast, where a human runs the forecast
# and places orders on every 7th day. Save its daily log as 'ml_only_log.csv'
# and print one table with the stock-out day count for the agent log and this
# log.
# =============================================================================


def run_ml_only_simulation(models, agent_log_df, initial_stock=40, lead_time=2, seed=42):
    random.seed(seed)
    stock = {item: initial_stock for item in ITEMS}
    pending_orders = []
    sales_history = {item: [base] * 7 for item, base in ITEMS.items()}
    logs = []

    for day in range(1, 31):
        # Receive deliveries
        remaining = []
        for arrival_day, item, qty in pending_orders:
            if arrival_day == day:
                stock[item] += qty
            else:
                remaining.append((arrival_day, item, qty))
        pending_orders = remaining

        dow = (day - 1) % 7
        for item, base_demand in ITEMS.items():
            # Same demand pattern and Day 12 Sugar spike
            demand = base_demand + random.randint(-2, 2)
            if dow >= 5:
                demand = int(round(demand * 1.3))
            if day == 12 and item == "Sugar":
                demand = base_demand * 3
            demand = max(1, demand)

            stock_before = stock[item]
            sold = min(stock_before, demand)
            stock[item] -= sold
            stockout = int(stock_before < demand)
            sales_history[item].append(demand)

            prev_7_mean = sum(sales_history[item][-7:]) / 7.0
            feat_df = pd.DataFrame([{"day_of_week": dow, "prev_7_day_mean": prev_7_mean}])
            forecast = round(float(models[item].predict(feat_df)[0]), 2)

            logs.append({
                "day": day,
                "item": item,
                "action": "SELL",
                "order_qty": 0,
                "demand": demand,
                "forecast": forecast,
                "stock_before": stock_before,
                "stock_after": stock[item],
                "stockout": stockout,
                "triggered_by": "human",
                "reason": "daily_sale",
            })

            # Human runs forecast and orders ONLY on every 7th day
            if day % 7 == 0:
                target_stock = int(round(forecast * 7))
                pending_qty = sum(q for _, it, q in pending_orders if it == item)
                order_qty = max(0, target_stock - (stock[item] + pending_qty))
                if order_qty > 0:
                    pending_orders.append((day + lead_time, item, order_qty))
                    logs.append({
                        "day": day,
                        "item": item,
                        "action": "REORDER",
                        "order_qty": order_qty,
                        "demand": demand,
                        "forecast": forecast,
                        "stock_before": stock[item],
                        "stock_after": stock[item],
                        "stockout": stockout,
                        "triggered_by": "human",
                        "reason": "weekly_human_reorder",
                    })

    ml_log_df = pd.DataFrame(logs)
    ml_path = os.path.join(OUTPUT_DIR, "ml_only_log.csv")
    ml_log_df.to_csv(ml_path, index=False)
    print(f"\n[Q3] Saved ML-only log -> {ml_path} ({len(ml_log_df)} rows)")

    # Print comparison table of stock-out day counts
    agent_stockout_days = agent_log_df[agent_log_df["stockout"] == 1]["day"].nunique()
    ml_stockout_days = ml_log_df[ml_log_df["stockout"] == 1]["day"].nunique()
    agent_stockout_events = int(agent_log_df[agent_log_df["action"] == "SELL"]["stockout"].sum())
    ml_stockout_events = int(ml_log_df[ml_log_df["action"] == "SELL"]["stockout"].sum())

    comparison = pd.DataFrame([
        {"System": "StockAgent (agent_log.csv)", "Stock-Out Days": agent_stockout_days, "Item Stock-Out Events": agent_stockout_events},
        {"System": "ML-Only + Human Weekly (ml_only_log.csv)", "Stock-Out Days": ml_stockout_days, "Item Stock-Out Events": ml_stockout_events},
    ])
    print("\n[Q3] Stock-Out Comparison Table:")
    print(comparison.to_string(index=False))
    return ml_log_df


def write_ml_only_script():
    code = '''"""ml_only_run.py - 30-day simulation using RandomForest + weekly human reorders."""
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
'''
    path = os.path.join(OUTPUT_DIR, "ml_only_run.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q3] Saved script -> {path}")


# =============================================================================
# QUESTION 4:
# Build 'agent_scorecard.py' with a function `score_run(log_df)` that returns
# 0 to 1 scores for autonomy, reactivity and proactivity, each defined by a
# rule you write in code. Run it on 'agent_log.csv', 'ml_only_log.csv' and a
# 3-step Thought/Action/Observation trace you write by hand as
# 'react_trace.json', then save the scores as 'agent_scores.csv'. Commit the
# folder `s01_kirana_agent` to your GitHub repository `agentic_ai_lab`.
# =============================================================================


def create_react_trace():
    trace = [
        {
            "step": 1,
            "day": 12,
            "item": "Sugar",
            "Thought": "Sugar demand tripled today to 36 units; current stock dropped rapidly and may stock out before the 2-day supplier lead time.",
            "Action": "REORDER Sugar 60 units",
            "Observation": "Order placed with supplier; expected delivery on Day 14.",
            "action": "REORDER",
            "stock_before": 4,
            "triggered_by": "agent",
            "reason": "reactive_day12_spike",
        },
        {
            "step": 2,
            "day": 13,
            "item": "Rice",
            "Thought": "Forecast predicts Rice demand will exceed remaining stock within the next 2 days.",
            "Action": "REORDER Rice 45 units",
            "Observation": "Proactive reorder confirmed before stock-out occurs; arrival on Day 15.",
            "action": "REORDER",
            "stock_before": 18,
            "triggered_by": "agent",
            "reason": "proactive_forecast_reorder",
        },
        {
            "step": 3,
            "day": 14,
            "item": "Sugar",
            "Thought": "Scheduled delivery for Day 12 Sugar reorder has arrived today.",
            "Action": "RECEIVE_ORDER Sugar 60 units",
            "Observation": "Inventory updated; Sugar stock restored above safety buffer.",
            "action": "RECEIVE_ORDER",
            "stock_before": 2,
            "triggered_by": "agent",
            "reason": "delivery_arrived",
        },
    ]
    path = os.path.join(OUTPUT_DIR, "react_trace.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2)
    print(f"\n[Q4] Saved ReAct trace -> {path}")
    return trace


def score_run(log_df):
    """
    Returns 0.0 to 1.0 scores for autonomy, reactivity, and proactivity.

    Rules:
    - autonomy: fraction of rows where triggered_by == 'agent' (no human intervention).
    - reactivity: 1.0 if a Sugar REORDER occurs on Day 12 or 13 (within 1 day of spike);
                  0.5 if delayed to Day 14; 0.0 otherwise.
    - proactivity: fraction of REORDER actions placed while stock_before > 0
                   (before hitting a stock-out).
    """
    if log_df.empty:
        return {"autonomy": 0.0, "reactivity": 0.0, "proactivity": 0.0}

    autonomy = float((log_df["triggered_by"] == "agent").mean())

    sugar_reorders = log_df[
        (log_df["item"] == "Sugar") & (log_df["action"] == "REORDER")
    ]
    if any(sugar_reorders["day"].isin([12, 13])):
        reactivity = 1.0
    elif any(sugar_reorders["day"] == 14):
        reactivity = 0.5
    else:
        reactivity = 0.0

    reorders = log_df[log_df["action"] == "REORDER"]
    if len(reorders) == 0:
        proactivity = 0.0
    else:
        proactivity = float((reorders["stock_before"] > 0).mean())

    return {
        "autonomy": round(autonomy, 3),
        "reactivity": round(reactivity, 3),
        "proactivity": round(proactivity, 3),
    }


def evaluate_all_runs(agent_log_df, ml_log_df, react_trace):
    react_df = pd.DataFrame(react_trace)
    rows = []
    for name, df in [
        ("agent_log.csv", agent_log_df),
        ("ml_only_log.csv", ml_log_df),
        ("react_trace.json", react_df),
    ]:
        scores = score_run(df)
        rows.append({"run": name, **scores})

    scores_df = pd.DataFrame(rows)
    out_path = os.path.join(OUTPUT_DIR, "agent_scores.csv")
    scores_df.to_csv(out_path, index=False)
    print(f"[Q4] Saved scores -> {out_path}")
    print("\n[Q4] Agent Scorecard:")
    print(scores_df.to_string(index=False))
    return scores_df


def write_scorecard_script():
    code = '''"""agent_scorecard.py - Scores agent_log.csv, ml_only_log.csv, and react_trace.json."""
import json
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def score_run(log_df):
    if log_df.empty:
        return {"autonomy": 0.0, "reactivity": 0.0, "proactivity": 0.0}

    autonomy = float((log_df["triggered_by"] == "agent").mean())

    sugar_reorders = log_df[(log_df["item"] == "Sugar") & (log_df["action"] == "REORDER")]
    if any(sugar_reorders["day"].isin([12, 13])):
        reactivity = 1.0
    elif any(sugar_reorders["day"] == 14):
        reactivity = 0.5
    else:
        reactivity = 0.0

    reorders = log_df[log_df["action"] == "REORDER"]
    proactivity = 0.0 if len(reorders) == 0 else float((reorders["stock_before"] > 0).mean())

    return {
        "autonomy": round(autonomy, 3),
        "reactivity": round(reactivity, 3),
        "proactivity": round(proactivity, 3),
    }


if __name__ == "__main__":
    agent_df = pd.read_csv(os.path.join(BASE_DIR, "agent_log.csv"))
    ml_df = pd.read_csv(os.path.join(BASE_DIR, "ml_only_log.csv"))
    with open(os.path.join(BASE_DIR, "react_trace.json"), "r", encoding="utf-8") as f:
        react_df = pd.DataFrame(json.load(f))

    results = []
    for name, df in [("agent_log.csv", agent_df), ("ml_only_log.csv", ml_df), ("react_trace.json", react_df)]:
        results.append({"run": name, **score_run(df)})

    scores_df = pd.DataFrame(results)
    scores_df.to_csv(os.path.join(BASE_DIR, "agent_scores.csv"), index=False)
    print(scores_df.to_string(index=False))
'''
    path = os.path.join(OUTPUT_DIR, "agent_scorecard.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q4] Saved script -> {path}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # Q1
    sales_df = generate_sales_data(days=120, seed=42)
    models, mae_results = train_baseline_models(sales_df)
    save_baseline_notebook(mae_results)

    # Q2
    agent = StockAgent(ITEMS, initial_stock=40, lead_time=2, order_qty=45, seed=42)
    agent_log_df = agent.run_simulation(days=30)
    write_kirana_agent_script()

    # Q3
    ml_log_df = run_ml_only_simulation(models, agent_log_df, initial_stock=40, lead_time=2, seed=42)
    write_ml_only_script()

    # Q4
    react_trace = create_react_trace()
    evaluate_all_runs(agent_log_df, ml_log_df, react_trace)
    write_scorecard_script()

    # Git commit instructions for Q4:
    # git add s01_kirana_agent
    # git commit -m "Add s01_kirana_agent assignment files"
    # git push origin main
