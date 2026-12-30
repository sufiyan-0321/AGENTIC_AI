"""kirana_agent.py - Autonomous StockAgent simulation."""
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
