"""bike_tools.py - LangChain tools for used two-wheeler listings (NO LlamaIndex)."""
import csv
import inspect
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LISTINGS_CSV = os.path.join(BASE_DIR, "bike_listings.csv")

try:
    from langchain_core.tools import tool as lc_tool
except ImportError:
    class _SimpleTool:
        def __init__(self, fn):
            self.fn = fn
            self.name = fn.__name__
            self.description = (fn.__doc__ or "").strip()

        def invoke(self, tool_input):
            if isinstance(tool_input, dict):
                return self.fn(**tool_input)
            first_arg = next(iter(inspect.signature(self.fn).parameters))
            return self.fn(**{first_arg: tool_input})

    def lc_tool(fn):
        return _SimpleTool(fn)


def _load():
    with open(LISTINGS_CSV, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lc_tool
def search_listings(city: str, max_price: int) -> list:
    """Search listings in city priced <= max_price, sorted cheapest first."""
    matches = [
        {"listing_id": r["listing_id"], "brand": r["brand"], "model_year": int(r["model_year"]),
         "km_driven": int(r["km_driven"]), "price_inr": int(r["price_inr"]), "city": r["city"]}
        for r in _load()
        if r["city"].lower() == city.strip().lower() and int(r["price_inr"]) <= int(max_price)
    ]
    matches.sort(key=lambda x: x["price_inr"])
    return matches


@lc_tool
def average_price(brand: str) -> dict:
    """Return average listing price in INR and count for a bike brand."""
    prices = [int(r["price_inr"]) for r in _load() if r["brand"].lower() == brand.strip().lower()]
    if not prices:
        return {"found": False, "brand": brand, "error": "Brand not found"}
    return {"found": True, "brand": brand, "listing_count": len(prices), "average_price_inr": round(sum(prices) / len(prices), 2)}


if __name__ == "__main__":
    print("Surat <= 60000 count:", len(search_listings.invoke({"city": "Surat", "max_price": 60000})))
    print("Veloce average_price:", average_price.invoke({"brand": "Veloce"}))
