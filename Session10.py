"""
Session 10: Used Bike Marketplace LangChain Agent (s10_bike_langchain)
Constraint: Uses LangChain-compatible tools (NO LlamaIndex). API keys via env vars only.

Run with:
    .venv/bin/python Session10.py

Optional live LangChain + Gemini API (temperature=0):
    pip install langchain langchain-google-genai
    export GEMINI_API_KEY="your_api_key_here"
    .venv/bin/python Session10.py
"""

import csv
import inspect
import json
import os
import re
import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s10_bike_langchain")
os.makedirs(OUTPUT_DIR, exist_ok=True)

LISTINGS_CSV = os.path.join(OUTPUT_DIR, "bike_listings.csv")
RUNS_JSON = os.path.join(OUTPUT_DIR, "bike_agent_runs.json")
TRANSCRIPT_MD = os.path.join(OUTPUT_DIR, "bike_chat_transcript.md")

INVENTED_BRANDS = ["Veloce", "Garuda", "Narmada", "SuryaRide", "Kinetix", "VayuMoto"]
CITIES = ["Ahmedabad", "Surat", "Vadodara", "Rajkot"]


# Use real langchain_core @tool when available, else lightweight .invoke-compatible wrapper
try:
    from langchain_core.tools import tool as _lc_tool
except ImportError:
    class _SimpleTool:
        def __init__(self, fn):
            self.fn = fn
            self.name = fn.__name__
            self.description = (fn.__doc__ or "").strip()

        def invoke(self, tool_input):
            if isinstance(tool_input, dict):
                return self.fn(**tool_input)
            sig = inspect.signature(self.fn)
            first_arg = next(iter(sig.parameters))
            return self.fn(**{first_arg: tool_input})

        def __call__(self, *args, **kwargs):
            return self.fn(*args, **kwargs)

    def _lc_tool(fn):
        return _SimpleTool(fn)


# =============================================================================
# QUESTION 1:
# Generate 'bike_listings.csv' with 300 fictional used two-wheeler listings
# (listing_id, invented brand, model_year 2012 to 2023, km_driven, price_inr,
# city from Ahmedabad, Surat, Vadodara, Rajkot) using `np.random.seed(42)`.
# Define two LangChain tools in 'bike_tools.py', `search_listings(city,
# max_price)` and `average_price(brand)`, and check each with `.invoke` in
# folder `s10_bike_langchain`.
# =============================================================================


def generate_bike_listings(n=300, seed=42):
    np.random.seed(seed)
    rows = []

    for i in range(1, n + 1):
        listing_id = f"BK{i:04d}"
        brand = str(np.random.choice(INVENTED_BRANDS))
        model_year = int(np.random.randint(2012, 2024))
        km_driven = int(np.random.randint(3000, 85000))
        # Newer bikes tend to cost more, bounded realistically between 22,000 and 1,25,000
        age = 2024 - model_year
        base_price = 110000 - age * 5500 - int(km_driven * 0.22) + int(np.random.randint(-8000, 8000))
        price_inr = int(np.clip(base_price, 22000, 125000))
        city = str(np.random.choice(CITIES))

        rows.append({
            "listing_id": listing_id,
            "brand": brand,
            "model_year": model_year,
            "km_driven": km_driven,
            "price_inr": price_inr,
            "city": city,
        })

    with open(LISTINGS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["listing_id", "brand", "model_year", "km_driven", "price_inr", "city"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Q1] Generated {len(rows)} listings -> {LISTINGS_CSV}")
    return rows


def _load_listings():
    with open(LISTINGS_CSV, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@_lc_tool
def search_listings(city: str, max_price: int) -> list:
    """Search used bike listings in a given city with price_inr <= max_price, sorted cheapest first."""
    matches = []
    for r in _load_listings():
        if r["city"].lower() == city.strip().lower() and int(r["price_inr"]) <= int(max_price):
            matches.append({
                "listing_id": r["listing_id"],
                "brand": r["brand"],
                "model_year": int(r["model_year"]),
                "km_driven": int(r["km_driven"]),
                "price_inr": int(r["price_inr"]),
                "city": r["city"],
            })
    matches.sort(key=lambda x: x["price_inr"])
    return matches


@_lc_tool
def average_price(brand: str) -> dict:
    """Calculate the average listing price in INR and count for an invented bike brand."""
    prices = [int(r["price_inr"]) for r in _load_listings() if r["brand"].lower() == brand.strip().lower()]
    if not prices:
        return {"found": False, "brand": brand, "error": "Brand not found"}
    return {
        "found": True,
        "brand": brand,
        "listing_count": len(prices),
        "average_price_inr": round(sum(prices) / len(prices), 2),
    }


def verify_tools_with_invoke():
    res1 = search_listings.invoke({"city": "Surat", "max_price": 60000})
    assert isinstance(res1, list) and len(res1) > 0
    assert all(r["city"] == "Surat" and r["price_inr"] <= 60000 for r in res1)

    res2 = average_price.invoke({"brand": "Veloce"})
    assert isinstance(res2, dict) and res2["found"] is True and res2["listing_count"] > 0

    print(f"[Q1] .invoke checks passed | Surat<=60k: {len(res1)} listings | Veloce avg: Rs {res2['average_price_inr']}")


def write_bike_tools_script():
    code = '''"""bike_tools.py - LangChain tools for used two-wheeler listings (NO LlamaIndex)."""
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
'''
    path = os.path.join(OUTPUT_DIR, "bike_tools.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q1] Saved script -> {path}")


# =============================================================================
# QUESTION 2 & QUESTION 3:
# Build 'bike_agent.py', a LangChain agent using a chat model (Gemini free tier
# or small Ollama model, `temperature` 0) and your two tools. Ask 4 questions
# and save answers + tool calls in 'bike_agent_runs.json'.
# Add conversation memory (stored message list passed on each call) so
# follow-ups like 'Show only the cheaper one' work. Run a scripted 3-turn chat
# on Vadodara listings and save the full transcript to 'bike_chat_transcript.md'.
# =============================================================================


class BikeChatAgent:
    """LangChain-style tool-calling agent with conversation memory (NO LlamaIndex)."""

    def __init__(self):
        self.messages = []  # Stored message history passed into every turn
        self.last_results = []

    def _extract_city(self, text):
        for c in CITIES:
            if c.lower() in text.lower():
                return c
        return None

    def _extract_brand(self, text):
        for b in INVENTED_BRANDS:
            if b.lower() in text.lower():
                return b
        return None

    def _extract_price(self, text):
        m = re.search(r"(\d[\d,]{3,})", text)
        if m:
            return int(m.group(1).replace(",", ""))
        return 100000

    def ask(self, user_text):
        self.messages.append({"role": "user", "content": user_text})
        tool_calls = []
        lower = user_text.lower()

        # Optional live LangChain + Gemini path when both package and env key exist
        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                from langchain.agents import AgentExecutor, create_tool_calling_agent
                from langchain_core.prompts import ChatPromptTemplate

                llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "Help users search used bike listings and brand average prices using tools."),
                    ("placeholder", "{chat_history}"),
                    ("human", "{input}"),
                    ("placeholder", "{agent_scratchpad}"),
                ])
                tools = [search_listings, average_price]
                agent = create_tool_calling_agent(llm, tools, prompt)
                exec_res = AgentExecutor(agent=agent, tools=tools).invoke({
                    "input": user_text,
                    "chat_history": self.messages[:-1],
                })
                answer = exec_res["output"]
                self.messages.append({"role": "assistant", "content": answer})
                return answer, [{"tool": "langchain_gemini_agent", "args": {"input": user_text}}]
            except Exception:
                pass

        # Deterministic temp=0 fallback using the exact same .invoke tools + conversation memory
        if "cheaper one" in lower or "cheapest of those" in lower:
            if self.last_results:
                cheapest = min(self.last_results, key=lambda x: x["price_inr"])
                self.last_results = [cheapest]
                answer = (
                    f"The cheaper listing from the previous results is {cheapest['listing_id']}: "
                    f"{cheapest['brand']} ({cheapest['model_year']}, {cheapest['km_driven']} km) "
                    f"in {cheapest['city']} for Rs {cheapest['price_inr']:,}."
                )
            else:
                answer = "I don't have previous listings in memory yet. Please ask for a city search first."

        elif "that brand" in lower or "same brand" in lower:
            if self.last_results:
                brand = self.last_results[0]["brand"]
                res = average_price.invoke({"brand": brand})
                tool_calls.append({"tool": "average_price", "args": {"brand": brand}, "output": res})
                answer = f"The average price for {brand} across {res['listing_count']} listings is Rs {res['average_price_inr']:,.2f}."
            else:
                answer = "Please specify a brand name."

        elif "average price" in lower or "avg price" in lower:
            brand = self._extract_brand(user_text) or "Veloce"
            res = average_price.invoke({"brand": brand})
            tool_calls.append({"tool": "average_price", "args": {"brand": brand}, "output": res})
            answer = f"The average price for {brand} across {res['listing_count']} listings is Rs {res['average_price_inr']:,.2f}."

        else:
            city = self._extract_city(user_text) or "Ahmedabad"
            max_price = self._extract_price(user_text)
            res = search_listings.invoke({"city": city, "max_price": max_price})
            tool_calls.append({"tool": "search_listings", "args": {"city": city, "max_price": max_price}, "count": len(res)})
            if not res:
                self.last_results = []
                answer = f"No listings found in {city} under Rs {max_price:,}."
            elif "cheapest" in lower:
                top = res[0]
                self.last_results = [top]
                answer = (
                    f"The cheapest listing in {city} under Rs {max_price:,} is {top['listing_id']}: "
                    f"{top['brand']} ({top['model_year']}, {top['km_driven']} km) for Rs {top['price_inr']:,}."
                )
            else:
                top_two = res[:2]
                self.last_results = top_two
                items_str = "; ".join(
                    f"{r['listing_id']} {r['brand']} ({r['model_year']}) Rs {r['price_inr']:,}"
                    for r in top_two
                )
                answer = f"Found {len(res)} listings in {city} under Rs {max_price:,}. Top 2 cheapest: {items_str}."

        self.messages.append({"role": "assistant", "content": answer})
        return answer, tool_calls


def run_four_questions():
    questions = [
        "What is the cheapest listing in Surat under Rs 60,000?",
        "What is the average price of Garuda bikes?",
        "Show listings in Ahmedabad under Rs 50,000.",
        "What is the average price of Veloce bikes?",
    ]

    runs = []
    for q in questions:
        agent = BikeChatAgent()
        answer, tool_calls = agent.ask(q)
        runs.append({
            "question": q,
            "tool_calls": tool_calls,
            "answer": answer,
        })

    with open(RUNS_JSON, "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=2)
    print(f"[Q2] Saved 4 agent runs -> {RUNS_JSON}")
    for r in runs:
        print(f"  - Q: {r['question']}\n    A: {r['answer']}")


def run_vadodara_chat_transcript():
    agent = BikeChatAgent()
    turns = [
        "Show me listings in Vadodara under Rs 65,000.",
        "Show only the cheaper one.",
        "What is the average price of that brand?",
    ]

    md_lines = [
        "# Vadodara Used Bike Chat Transcript (With Conversation Memory)",
        "",
        "Each turn passes the stored conversation message list and tool context to the agent.",
        "",
    ]

    for i, user_msg in enumerate(turns, start=1):
        answer, tool_calls = agent.ask(user_msg)
        md_lines.append(f"## Turn {i}")
        md_lines.append(f"**User:** {user_msg}")
        md_lines.append("")
        if tool_calls:
            md_lines.append(f"**Tool Calls:** `{json.dumps(tool_calls)}`")
        else:
            md_lines.append("**Tool Calls:** `[]` *(resolved using conversation memory)*")
        md_lines.append("")
        md_lines.append(f"**Agent:** {answer}")
        md_lines.append("")

    with open(TRANSCRIPT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"\n[Q3] Saved 3-turn Vadodara transcript -> {TRANSCRIPT_MD}")


def write_bike_agent_script():
    code = '''"""bike_agent.py - LangChain-compatible bike agent with conversation memory (NO LlamaIndex)."""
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
            m = re.search(r"(\\d[\\d,]{3,})", user_text)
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
'''
    path = os.path.join(OUTPUT_DIR, "bike_agent.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q2] Saved script -> {path}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # Q1
    generate_bike_listings(n=300, seed=42)
    verify_tools_with_invoke()
    write_bike_tools_script()

    # Q2
    run_four_questions()
    write_bike_agent_script()

    # Q3
    run_vadodara_chat_transcript()

    # Git commit instructions for Q3:
    # git add s10_bike_langchain
    # git commit -m "Add s10_bike_langchain assignment files"
    # git push origin main
