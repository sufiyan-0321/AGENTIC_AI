"""plan_tools.py - Mobile usage lookup and cheapest plan recommender."""
import csv
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USAGE_CSV = os.path.join(BASE_DIR, "recharge_usage.csv")

PLANS = [
    {"price_inr": 199, "data_gb": 10.0, "calls_min": 300, "name": "Starter 199"},
    {"price_inr": 299, "data_gb": 25.0, "calls_min": 1000, "name": "Value 299"},
    {"price_inr": 479, "data_gb": 45.0, "calls_min": 2500, "name": "Power 479"},
    {"price_inr": 719, "data_gb": 80.0, "calls_min": 5000, "name": "Max 719"},
]


def usage_of(subscriber_id):
    with open(USAGE_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["subscriber_id"] == subscriber_id:
                return {
                    "found": True,
                    "subscriber_id": subscriber_id,
                    "data_gb": float(row["data_gb"]),
                    "calls_min": int(row["calls_min"]),
                    "current_plan_inr": int(row["current_plan_inr"]),
                }
    return {"found": False, "subscriber_id": subscriber_id, "error": "Subscriber not found"}


def recommend_plan(data_gb, calls_min):
    for plan in PLANS:
        if data_gb <= plan["data_gb"] and calls_min <= plan["calls_min"]:
            return {"recommended_plan": plan["name"], "price_inr": plan["price_inr"], "data_allowance_gb": plan["data_gb"], "calls_allowance_min": plan["calls_min"]}
    top = PLANS[-1]
    return {"recommended_plan": top["name"], "price_inr": top["price_inr"], "data_allowance_gb": top["data_gb"], "calls_allowance_min": top["calls_min"]}


if __name__ == "__main__":
    assert recommend_plan(5.0, 200)["price_inr"] == 199
    assert recommend_plan(18.0, 800)["price_inr"] == 299
    assert recommend_plan(40.0, 1500)["price_inr"] == 479
    assert recommend_plan(55.0, 3000)["price_inr"] == 719
    assert usage_of("SUB001")["found"] is True
    print("All 5 plan_tools tests passed!")
