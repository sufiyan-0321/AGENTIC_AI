"""fest_tools.py - Ticket lookup tools for Aavishkar 2026."""
import csv
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TICKETS_CSV = os.path.join(BASE_DIR, "fest_tickets.csv")


def _load():
    with open(TICKETS_CSV, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def seats_left(day, category):
    day = int(day)
    for r in _load():
        if int(r["day"]) == day and r["category"].lower() == str(category).strip().lower():
            return {"found": True, "day": day, "category": r["category"], "seats_left": int(r["seats_total"]) - int(r["seats_sold"])}
    return {"found": False, "error": "Not found"}


def ticket_price(day, category):
    day = int(day)
    for r in _load():
        if int(r["day"]) == day and r["category"].lower() == str(category).strip().lower():
            return {"found": True, "day": day, "category": r["category"], "price_inr": int(r["price_inr"])}
    return {"found": False, "error": "Not found"}


if __name__ == "__main__":
    print(ticket_price(2, "Alumni"))
    print(seats_left(2, "Alumni"))
