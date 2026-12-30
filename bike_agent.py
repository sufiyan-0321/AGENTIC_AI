"""bike_agent.py - LangChain-compatible bike agent with conversation memory (NO LlamaIndex)."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_tools import search_listings, average_price

CITIES = ["Ahmedabad", "Surat", "Vadodara", "Rajkot"]
BRANDS = ["Veloce", "Garuda", "Narmada", "SuryaRide", "Kinetix", "VayuMoto"]


class BikeChatAgent:
    def __init__(self):
        self.messages = []
        self.last_results = []

    def ask(self, user_text):
        self.messages.append({"role": "user", "content": user_text})
        low = user_text.lower()
        calls = []

        if "cheaper one" in low and self.last_results:
            c = min(self.last_results, key=lambda x: x["price_inr"])
            self.last_results = [c]
            ans = f"Cheaper option: {c['listing_id']} {c['brand']} ({c['model_year']}) in {c['city']} for Rs {c['price_inr']:,}."
        elif "that brand" in low and self.last_results:
            b = self.last_results[0]["brand"]
            res = average_price.invoke({"brand": b})
            calls.append({"tool": "average_price", "args": {"brand": b}})
            ans = f"Average price of {b}: Rs {res['average_price_inr']:,.2f} ({res['listing_count']} listings)."
        elif "average price" in low:
            b = next((x for x in BRANDS if x.lower() in low), "Veloce")
            res = average_price.invoke({"brand": b})
            calls.append({"tool": "average_price", "args": {"brand": b}})
            ans = f"Average price of {b}: Rs {res['average_price_inr']:,.2f}."
        else:
            city = next((x for x in CITIES if x.lower() in low), "Ahmedabad")
            m = re.search(r"(\d[\d,]{3,})", user_text)
            mp = int(m.group(1).replace(",", "")) if m else 100000
            res = search_listings.invoke({"city": city, "max_price": mp})
            calls.append({"tool": "search_listings", "args": {"city": city, "max_price": mp}})
            self.last_results = res[:2]
            ans = "; ".join(f"{r['listing_id']} {r['brand']} Rs {r['price_inr']:,}" for r in self.last_results) or "No matches."

        self.messages.append({"role": "assistant", "content": ans})
        return ans, calls


if __name__ == "__main__":
    a = BikeChatAgent()
    for q in ["Show listings in Vadodara under Rs 65,000.", "Show only the cheaper one.", "What is the average price of that brand?"]:
        ans, calls = a.ask(q)
        print("Q:", q, "| Calls:", calls, "| A:", ans)
