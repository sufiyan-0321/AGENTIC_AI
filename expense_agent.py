"""expense_agent.py - Multimodal expense parser (image, audio, text) -> expenses.csv + mock webhook."""
import csv
import os
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPENSES_CSV = os.path.join(BASE_DIR, "expenses.csv")
MOCK_ZAP_URL = "http://127.0.0.1:5055/hooks/catch/expense"


def add_expense(shop, total_inr, category, source):
    row = {"shop": shop, "total_inr": int(total_inr), "category": category, "source": source}
    exists = os.path.exists(EXPENSES_CSV) and os.path.getsize(EXPENSES_CSV) > 0
    with open(EXPENSES_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["shop", "total_inr", "category", "source"])
        if not exists:
            w.writeheader()
        w.writerow(row)
    return row


def send_to_automation(expense):
    return requests.post(MOCK_ZAP_URL, json=expense, timeout=5).json()


if __name__ == "__main__":
    print("Ready! Set GEMINI_API_KEY env var and run Session13.py for full multimodal pipeline.")
