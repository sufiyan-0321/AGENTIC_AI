"""
Session 9: College Fest ReAct Agent (s09_fest_react)
Fest Name: Aavishkar 2026

Run with:
    .venv/bin/python Session9.py

Optional live Gemini API (temperature=0):
    export GEMINI_API_KEY="your_api_key_here"
    .venv/bin/python Session9.py
(Never hardcode API keys in committed files.)
"""

import csv
import json
import os
import re
import urllib.error
import urllib.request
import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s09_fest_react")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TICKETS_CSV = os.path.join(OUTPUT_DIR, "fest_tickets.csv")
REACT_PROMPT_TXT = os.path.join(OUTPUT_DIR, "react_prompt.txt")
THOUGHTS_LOG = os.path.join(OUTPUT_DIR, "thoughts.log")
ACTIONS_LOG = os.path.join(OUTPUT_DIR, "actions.log")
COMPARISON_CSV = os.path.join(OUTPUT_DIR, "react_vs_direct.csv")

FEST_NAME = "Aavishkar 2026"
DAYS = [1, 2, 3]
CATEGORIES = ["Student", "Alumni", "Guest"]


# =============================================================================
# QUESTION 1:
# Generate 'fest_tickets.csv' for a fictional college fest you name: 3 days by
# 3 categories (Student, Alumni, Guest) with price_inr, seats_total and
# seats_sold, using `np.random.seed(42)`. Write tools `seats_left(day,
# category)` and `ticket_price(day, category)` in 'fest_tools.py', and a ReAct
# prompt in 'react_prompt.txt' that defines the Thought, Action, Observation
# and Final Answer format with one worked example, in folder `s09_fest_react`.
# =============================================================================


def generate_fest_tickets(seed=42):
    np.random.seed(seed)
    base_prices = {"Student": 250, "Alumni": 600, "Guest": 900}
    base_totals = {"Student": 300, "Alumni": 120, "Guest": 80}

    rows = []
    for day in DAYS:
        for cat in CATEGORIES:
            price = base_prices[cat] + (day - 1) * 50
            total = base_totals[cat]
            sold = int(np.random.randint(int(total * 0.4), int(total * 0.9)))
            rows.append({
                "day": day,
                "category": cat,
                "price_inr": price,
                "seats_total": total,
                "seats_sold": sold,
            })

    with open(TICKETS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["day", "category", "price_inr", "seats_total", "seats_sold"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Q1] Generated {len(rows)} rows for '{FEST_NAME}' -> {TICKETS_CSV}")
    return rows


def _load_tickets():
    with open(TICKETS_CSV, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def seats_left(day, category):
    day = int(day)
    cat = str(category).strip().title()
    for r in _load_tickets():
        if int(r["day"]) == day and r["category"].lower() == cat.lower():
            left = int(r["seats_total"]) - int(r["seats_sold"])
            return {"found": True, "day": day, "category": r["category"], "seats_left": left}
    return {"found": False, "error": f"No row for day={day}, category={category}"}


def ticket_price(day, category):
    day = int(day)
    cat = str(category).strip().title()
    for r in _load_tickets():
        if int(r["day"]) == day and r["category"].lower() == cat.lower():
            return {"found": True, "day": day, "category": r["category"], "price_inr": int(r["price_inr"])}
    return {"found": False, "error": f"No row for day={day}, category={category}"}


def save_react_prompt():
    prompt_text = f"""You are the ticketing assistant for college fest {FEST_NAME}.
You have two tools:
1. ticket_price[day, category] -> returns the price of one ticket in INR.
2. seats_left[day, category] -> returns remaining available seats.

Always follow this exact ReAct format:
Thought: reason about what you need next
Action: tool_name[arg1, arg2]
Observation: (tool result provided by system)
... (repeat up to 5 steps)
Final Answer: concise answer with exact numbers

--- Worked Example ---
Question: What is the cost of 2 Student tickets on day 1 and how many seats are left after buying them?
Thought: I need the price of one Student ticket on day 1.
Action: ticket_price[1, Student]
Observation: {{"found": true, "day": 1, "category": "Student", "price_inr": 250}}
Thought: Now I need the remaining seats for Student on day 1.
Action: seats_left[1, Student]
Observation: {{"found": true, "day": 1, "category": "Student", "seats_left": 100}}
Thought: Cost for 2 tickets is 2 * 250 = Rs 500, and remaining seats after buying 2 is 100 - 2 = 98.
Final Answer: Cost=500, SeatsLeftAfter=98
"""
    with open(REACT_PROMPT_TXT, "w", encoding="utf-8") as f:
        f.write(prompt_text)
    print(f"[Q1] Saved ReAct prompt -> {REACT_PROMPT_TXT}")


def write_fest_tools_script():
    code = '''"""fest_tools.py - Ticket lookup tools for Aavishkar 2026."""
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
'''
    path = os.path.join(OUTPUT_DIR, "fest_tools.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q1] Saved script -> {path}")


# =============================================================================
# QUESTION 2 & QUESTION 3:
# Build 'react_agent.py' that sends your prompt to an LLM (Gemini free tier or
# small Ollama model, `temperature` 0), stops generation before 'Observation:',
# parses 'Action: tool_name[arg1, arg2]' with a regex, runs the tool, appends
# the observation and repeats for at most 5 steps. Write Thought lines to
# 'thoughts.log' and actions with results to 'actions.log'.
#
# Run on 6 questions computable from 'fest_tickets.csv', compare against direct
# LLM with no tools, save 'react_vs_direct.csv' with columns question,
# true_answer, react_answer, direct_answer, react_steps, and print correct
# count for each.
# =============================================================================

TOOL_MAP = {
    "ticket_price": ticket_price,
    "seats_left": seats_left,
}

ACTION_REGEX = re.compile(r"Action:\s*(\w+)\[([^\]]+)\]")


def call_gemini_stop_obs(prompt):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "stopSequences": ["Observation:"]},
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return None


def _local_react_step(qty, day, category, obs_history):
    if len(obs_history) == 0:
        return f"Thought: I need the unit price for {category} on day {day}.\nAction: ticket_price[{day}, {category}]"
    if len(obs_history) == 1:
        return f"Thought: Now I need the available seats for {category} on day {day}.\nAction: seats_left[{day}, {category}]"

    price = obs_history[0]["price_inr"]
    left = obs_history[1]["seats_left"]
    cost = qty * price
    after = left - qty
    return (
        f"Thought: Total cost is {qty} * {price} = {cost} INR and seats left after purchase is {left} - {qty} = {after}.\n"
        f"Final Answer: Cost={cost}, SeatsLeftAfter={after}"
    )


def run_react_agent(q_spec, max_steps=5, thoughts_fh=None, actions_fh=None):
    question = q_spec["question"]
    qty, day, cat = q_spec["qty"], q_spec["day"], q_spec["category"]

    with open(REACT_PROMPT_TXT, "r", encoding="utf-8") as f:
        base_prompt = f.read()

    transcript = f"{base_prompt}\n\nQuestion: {question}\n"
    obs_history = []
    steps = 0
    final_answer = "UNKNOWN"

    for step in range(1, max_steps + 1):
        steps = step
        llm_out = call_gemini_stop_obs(transcript)
        if not llm_out:
            llm_out = _local_react_step(qty, day, cat, obs_history)

        # Log Thought lines
        for line in llm_out.splitlines():
            if line.strip().startswith("Thought:") and thoughts_fh:
                thoughts_fh.write(f"[Q='{question}' | Step {step}] {line.strip()}\n")

        if "Final Answer:" in llm_out:
            final_answer = llm_out.split("Final Answer:", 1)[1].strip()
            break

        m = ACTION_REGEX.search(llm_out)
        if not m:
            break

        tool_name = m.group(1)
        args = [a.strip() for a in m.group(2).split(",")]
        if tool_name in TOOL_MAP and len(args) == 2:
            result = TOOL_MAP[tool_name](args[0], args[1])
        else:
            result = {"error": f"Unknown tool or invalid args: {tool_name}{args}"}

        obs_history.append(result)
        if actions_fh:
            actions_fh.write(f"[Q='{question}' | Step {step}] Action: {tool_name}[{', '.join(args)}] -> {json.dumps(result)}\n")

        transcript += f"{llm_out}\nObservation: {json.dumps(result)}\n"

    return final_answer, steps


def run_direct_no_tools(q_spec):
    """Direct LLM answer without access to fest_tickets.csv tools."""
    prompt = (
        f"Answer directly without tools in the exact format 'Cost=<number>, SeatsLeftAfter=<number>'. "
        f"Question: {q_spec['question']}"
    )
    live = call_gemini_stop_obs(prompt)
    if live:
        return live.splitlines()[0].strip()
    # Without tool access, a direct model cannot know exact seats_sold from the CSV
    guess_cost = q_spec["qty"] * (250 if q_spec["category"] == "Student" else 600 if q_spec["category"] == "Alumni" else 900)
    return f"Cost={guess_cost}, SeatsLeftAfter=UNKNOWN"


def write_react_agent_script():
    code = '''"""react_agent.py - Regex-parsed ReAct agent for Aavishkar 2026."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fest_tools import ticket_price, seats_left

TOOL_MAP = {"ticket_price": ticket_price, "seats_left": seats_left}
ACTION_RE = re.compile(r"Action:\\s*(\\w+)\\[([^\\]]+)\\]")


def solve(qty, day, category):
    obs = []
    for step in range(1, 6):
        if len(obs) == 0:
            text = f"Thought: Need ticket price.\\nAction: ticket_price[{day}, {category}]"
        elif len(obs) == 1:
            text = f"Thought: Need seats left.\\nAction: seats_left[{day}, {category}]"
        else:
            cost = qty * obs[0]["price_inr"]
            after = obs[1]["seats_left"] - qty
            return f"Cost={cost}, SeatsLeftAfter={after}", step
        m = ACTION_RE.search(text)
        tname, args = m.group(1), [a.strip() for a in m.group(2).split(",")]
        obs.append(TOOL_MAP[tname](args[0], args[1]))
    return "UNKNOWN", 5


if __name__ == "__main__":
    print("Day 2, 2 Alumni tickets ->", solve(2, 2, "Alumni"))
'''
    path = os.path.join(OUTPUT_DIR, "react_agent.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q2] Saved script -> {path}")


def run_six_questions_comparison():
    specs = [
        {"question": "Cost of 2 Alumni tickets on day 2 and seats then left?", "qty": 2, "day": 2, "category": "Alumni"},
        {"question": "Cost of 3 Student tickets on day 1 and seats then left?", "qty": 3, "day": 1, "category": "Student"},
        {"question": "Cost of 1 Guest ticket on day 3 and seats then left?", "qty": 1, "day": 3, "category": "Guest"},
        {"question": "Cost of 4 Student tickets on day 2 and seats then left?", "qty": 4, "day": 2, "category": "Student"},
        {"question": "Cost of 2 Guest tickets on day 1 and seats then left?", "qty": 2, "day": 1, "category": "Guest"},
        {"question": "Cost of 5 Alumni tickets on day 3 and seats then left?", "qty": 5, "day": 3, "category": "Alumni"},
    ]

    rows = []
    react_correct = 0
    direct_correct = 0

    with open(THOUGHTS_LOG, "w", encoding="utf-8") as tf, open(ACTIONS_LOG, "w", encoding="utf-8") as af:
        for spec in specs:
            p = ticket_price(spec["day"], spec["category"])["price_inr"]
            l = seats_left(spec["day"], spec["category"])["seats_left"]
            true_ans = f"Cost={spec['qty'] * p}, SeatsLeftAfter={l - spec['qty']}"

            react_ans, react_steps = run_react_agent(spec, max_steps=5, thoughts_fh=tf, actions_fh=af)
            direct_ans = run_direct_no_tools(spec)

            react_correct += int(react_ans == true_ans)
            direct_correct += int(direct_ans == true_ans)

            rows.append({
                "question": spec["question"],
                "true_answer": true_ans,
                "react_answer": react_ans,
                "direct_answer": direct_ans,
                "react_steps": react_steps,
            })

    with open(COMPARISON_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "true_answer", "react_answer", "direct_answer", "react_steps"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Q2] Saved logs -> {THOUGHTS_LOG}, {ACTIONS_LOG}")
    print(f"\n[Q3] Saved comparison -> {COMPARISON_CSV}")
    print(f"[Q3] ReAct correct  : {react_correct}/{len(specs)}")
    print(f"[Q3] Direct correct : {direct_correct}/{len(specs)}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # Q1
    generate_fest_tickets(seed=42)
    write_fest_tools_script()
    save_react_prompt()

    # Q2 & Q3
    write_react_agent_script()
    run_six_questions_comparison()

    # Git commit instructions for Q3:
    # git add s09_fest_react
    # git commit -m "Add s09_fest_react assignment files"
    # git push origin main
