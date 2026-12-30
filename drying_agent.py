"""drying_agent.py - Extracts city (with fuzzy typo fix) and gives 2-sentence drying advice."""
import difflib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drying_tools import get_hourly_forecast, best_drying_window, advisory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CITIES = ["Ahmedabad", "Surat", "Rajkot"]


def extract_city(msg):
    for tok in re.findall(r"[A-Za-z]+", msg):
        m = difflib.get_close_matches(tok.title(), CITIES, n=1, cutoff=0.72)
        if m:
            return m[0]
    return None


def respond(msg):
    city = extract_city(msg)
    if not city:
        return "Could you please share your city name so I can check the forecast? Once you share it, I will suggest the best 3-hour drying window."
    fc_path = os.path.join(BASE_DIR, f"forecast_{city.lower()}.json")
    fc = json.load(open(fc_path, encoding="utf-8")) if os.path.exists(fc_path) else get_hourly_forecast(city)
    win = best_drying_window(fc, 3)
    adv = advisory(win)
    return f"The best 3-hour drying window in {city} is {win['start_time'][11:]} to {win['end_time'][11:]} with an average temperature of {win['avg_temp_c']}°C. Our advisory for this window is '{adv}'."


if __name__ == "__main__":
    for q in [
        "When should I dry clothes in Ahmedabad today?",
        "Can I hang bedsheets outside in Ahmedabd?",
        "When is the best time to dry my laundry?",
    ]:
        print("Q:", q)
        print("A:", respond(q))
