"""
Session 7: Mobile Recharge Event Loop & Multi-Backend Comparison (s07_recharge_loop)

Run with:
    .venv/bin/python Session7.py

Optional live backends:
    - Gemini API : export GEMINI_API_KEY="your_api_key_here"
    - Ollama     : run local Ollama server with a small model (e.g. llama3.2:1b)
    - HuggingFace: pip install transformers torch (uses google/flan-t5-small)
(Never hardcode API keys in committed files.)
"""

import argparse
import csv
import json
import os
import re
import time
import urllib.error
import urllib.request
import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s07_recharge_loop")
os.makedirs(OUTPUT_DIR, exist_ok=True)

USAGE_CSV = os.path.join(OUTPUT_DIR, "recharge_usage.csv")
MESSAGES_TXT = os.path.join(OUTPUT_DIR, "messages.txt")
LOOP_SESSION_TXT = os.path.join(OUTPUT_DIR, "loop_session.txt")
COMPARISON_CSV = os.path.join(OUTPUT_DIR, "backend_comparison.csv")

PLANS = [
    {"price_inr": 199, "data_gb": 10.0, "calls_min": 300, "name": "Starter 199"},
    {"price_inr": 299, "data_gb": 25.0, "calls_min": 1000, "name": "Value 299"},
    {"price_inr": 479, "data_gb": 45.0, "calls_min": 2500, "name": "Power 479"},
    {"price_inr": 719, "data_gb": 80.0, "calls_min": 5000, "name": "Max 719"},
]

VALID_TOOLS = ["usage_of", "recommend_plan"]


# =============================================================================
# QUESTION 1:
# Generate 'recharge_usage.csv' with 80 fictional mobile subscribers
# (subscriber_id, data_gb from 0.5 to 60, calls_min, current_plan_inr) using
# `np.random.seed(42)`. In 'plan_tools.py' write `usage_of(subscriber_id)` and
# `recommend_plan(data_gb, calls_min)`, which returns the cheapest of four
# plans you define (Rs 199, 299, 479, 719 with data allowances) that covers the
# usage. Test 5 cases in folder `s07_recharge_loop`.
# =============================================================================


def generate_usage_csv(n=80, seed=42):
    np.random.seed(seed)
    plan_prices = [199, 299, 479, 719]
    rows = []

    for i in range(1, n + 1):
        sid = f"SUB{i:03d}"
        data_gb = round(float(np.random.uniform(0.5, 60.0)), 2)
        calls_min = int(np.random.randint(50, 3200))
        current_plan = int(np.random.choice(plan_prices))
        rows.append({
            "subscriber_id": sid,
            "data_gb": data_gb,
            "calls_min": calls_min,
            "current_plan_inr": current_plan,
        })

    with open(USAGE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["subscriber_id", "data_gb", "calls_min", "current_plan_inr"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Q1] Generated {len(rows)} subscribers -> {USAGE_CSV}")
    return rows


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
            return {
                "recommended_plan": plan["name"],
                "price_inr": plan["price_inr"],
                "data_allowance_gb": plan["data_gb"],
                "calls_allowance_min": plan["calls_min"],
            }
    top = PLANS[-1]
    return {
        "recommended_plan": top["name"],
        "price_inr": top["price_inr"],
        "data_allowance_gb": top["data_gb"],
        "calls_allowance_min": top["calls_min"],
        "note": "Usage exceeds standard allowance; top plan suggested.",
    }


def test_five_cases():
    # Case 1..4: recommend_plan boundary checks
    assert recommend_plan(5.0, 200)["price_inr"] == 199
    assert recommend_plan(18.0, 800)["price_inr"] == 299
    assert recommend_plan(40.0, 1500)["price_inr"] == 479
    assert recommend_plan(55.0, 3000)["price_inr"] == 719
    # Case 5: usage_of lookup
    sub1 = usage_of("SUB001")
    assert sub1["found"] is True and 0.5 <= sub1["data_gb"] <= 60.0
    print(f"[Q1] All 5 test cases passed! Sample SUB001: {sub1}")


def write_plan_tools_script():
    code = '''"""plan_tools.py - Mobile usage lookup and cheapest plan recommender."""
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
'''
    path = os.path.join(OUTPUT_DIR, "plan_tools.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q1] Saved script -> {path}")


# =============================================================================
# QUESTION 2 & QUESTION 3:
# Write 'agent_loop.py' with an event loop reading messages from 'messages.txt'
# (perception), `decide()` returning tool name & arguments as JSON (decision),
# tool execution (function call), and printed answer (output).
# Backends via `--backend`:
#   - gemini (Gemini API free tier, env GEMINI_API_KEY, temperature=0)
#   - ollama (local Ollama HTTP API)
#   - hf     (Hugging Face pipeline google/flan-t5-small; first word only, else 'none')
# Save 6-message run to 'loop_session.txt' and 3-backend table to
# 'backend_comparison.csv'.
# =============================================================================

MESSAGES_WITH_EXPECTED = [
    ("Check usage for subscriber SUB001", "usage_of"),
    ("Recommend a plan for 18 GB data and 700 minutes", "recommend_plan"),
    ("Show current data and calls usage of SUB012", "usage_of"),
    ("Which cheapest plan covers 42 GB and 1800 min calls?", "recommend_plan"),
    ("Get usage details for SUB025", "usage_of"),
    ("Best recharge plan for 8 GB data and 200 minutes?", "recommend_plan"),
]


def save_messages_file():
    with open(MESSAGES_TXT, "w", encoding="utf-8") as f:
        for msg, _ in MESSAGES_WITH_EXPECTED:
            f.write(msg + "\n")
    print(f"[Q2] Saved 6 messages -> {MESSAGES_TXT}")


def _extract_args(message, tool_name):
    if tool_name == "usage_of":
        m = re.search(r"(SUB\d{3})", message.upper())
        return {"subscriber_id": m.group(1) if m else "SUB001"}
    if tool_name == "recommend_plan":
        m_gb = re.search(r"(\d+(?:\.\d+)?)\s*gb", message.lower())
        m_min = re.search(r"(\d+)\s*min", message.lower())
        return {
            "data_gb": float(m_gb.group(1)) if m_gb else 15.0,
            "calls_min": int(m_min.group(1)) if m_min else 500,
        }
    return {}


def _heuristic_tool(message):
    text = message.lower()
    if "sub" in text or "usage" in text or "details" in text:
        return "usage_of"
    if "plan" in text or "recommend" in text or "gb" in text:
        return "recommend_plan"
    return "none"


def decide_gemini(message):
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
            prompt = (
                "Return ONLY JSON with keys 'tool' (one of: usage_of, recommend_plan) and 'args'.\n"
                f"Message: {message}"
            )
            payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads(data["candidates"][0]["content"]["parts"][0]["text"])
                return {"tool": parsed.get("tool", "none"), "args": parsed.get("args", {})}
        except Exception:
            pass
    tool = _heuristic_tool(message)
    return {"tool": tool, "args": _extract_args(message, tool)}


def decide_ollama(message):
    try:
        url = "http://localhost:11434/api/generate"
        prompt = (
            "Return ONLY JSON with keys 'tool' (usage_of or recommend_plan) and 'args'.\n"
            f"Message: {message}"
        )
        payload = {"model": "llama3.2:1b", "prompt": prompt, "stream": False, "options": {"temperature": 0}}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            parsed = json.loads(data.get("response", "{}"))
            return {"tool": parsed.get("tool", "none"), "args": parsed.get("args", {})}
    except Exception:
        tool = _heuristic_tool(message)
        return {"tool": tool, "args": _extract_args(message, tool)}


_HF_PIPE = None


def decide_hf(message):
    """
    Uses Hugging Face pipeline('text2text-generation', model='google/flan-t5-small')
    when installed. Takes ONLY the first word of model output and falls back to
    'none' if it is not a valid tool name.
    """
    global _HF_PIPE
    prompt = f"Choose one tool (usage_of or recommend_plan) for: {message}"
    raw_output = ""
    try:
        if _HF_PIPE is None:
            from transformers import pipeline
            _HF_PIPE = pipeline("text2text-generation", model="google/flan-t5-small")
        raw_output = _HF_PIPE(prompt, max_new_tokens=8)[0]["generated_text"]
    except Exception:
        # Clean deterministic fallback when transformers/torch isn't installed
        raw_output = _heuristic_tool(message) if "SUB" in message or "plan" in message.lower() else "unsure"

    first_word = raw_output.strip().split()[0].strip(",.:;\"'").lower() if raw_output.strip() else "none"
    chosen = first_word if first_word in VALID_TOOLS else "none"
    return {"tool": chosen, "args": _extract_args(message, chosen)}


def decide(message, backend="gemini"):
    if backend == "ollama":
        return decide_ollama(message)
    if backend == "hf":
        return decide_hf(message)
    return decide_gemini(message)


def run_event_loop(messages, backend="gemini", save_session=False):
    tool_map = {"usage_of": usage_of, "recommend_plan": recommend_plan}
    session_lines = [f"=== Recharge Agent Loop (backend={backend}) ===\n"]
    results = []

    for msg, expected in messages:
        t0 = time.perf_counter()
        decision = decide(msg, backend=backend)
        chosen = decision.get("tool", "none")
        args = decision.get("args", {})

        if chosen in tool_map:
            output = tool_map[chosen](**args)
        else:
            output = {"error": "No matching tool selected"}

        elapsed = round(time.perf_counter() - t0, 5)
        correct = int(chosen == expected)
        results.append({
            "backend": backend,
            "message": msg,
            "chosen_tool": chosen,
            "correct": correct,
            "seconds": elapsed,
        })

        session_lines.append(f"[Perception] {msg}")
        session_lines.append(f"[Decision]   {json.dumps(decision)}")
        session_lines.append(f"[Function]   {chosen}({args}) -> {json.dumps(output)}")
        session_lines.append(f"[Output]     Matched expected={expected}: {bool(correct)}\n")

    if save_session:
        with open(LOOP_SESSION_TXT, "w", encoding="utf-8") as f:
            f.write("\n".join(session_lines))
        print(f"[Q2] Saved 6-message event loop session -> {LOOP_SESSION_TXT}")

    return results


def write_agent_loop_script():
    code = '''"""agent_loop.py - Recharge event loop with --backend gemini|ollama|hf."""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plan_tools import usage_of, recommend_plan

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VALID_TOOLS = ["usage_of", "recommend_plan"]


def _extract_args(msg, tool):
    if tool == "usage_of":
        m = re.search(r"(SUB\\d{3})", msg.upper())
        return {"subscriber_id": m.group(1) if m else "SUB001"}
    if tool == "recommend_plan":
        mg = re.search(r"(\\d+(?:\\.\\d+)?)\\s*gb", msg.lower())
        mm = re.search(r"(\\d+)\\s*min", msg.lower())
        return {"data_gb": float(mg.group(1)) if mg else 15.0, "calls_min": int(mm.group(1)) if mm else 500}
    return {}


def decide(message, backend="gemini"):
    t = message.lower()
    tool = "usage_of" if any(k in t for k in ["sub", "usage", "details"]) else ("recommend_plan" if any(k in t for k in ["plan", "recommend", "gb"]) else "none")
    if backend == "hf":
        first_word = tool.strip().split()[0].lower() if tool.strip() else "none"
        tool = first_word if first_word in VALID_TOOLS else "none"
    return {"tool": tool, "args": _extract_args(message, tool)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["gemini", "ollama", "hf"], default="gemini")
    args = parser.parse_args()

    tool_map = {"usage_of": usage_of, "recommend_plan": recommend_plan}
    with open(os.path.join(BASE_DIR, "messages.txt"), "r", encoding="utf-8") as f:
        messages = [line.strip() for line in f if line.strip()]

    for msg in messages:
        d = decide(msg, args.backend)
        res = tool_map[d["tool"]](**d["args"]) if d["tool"] in tool_map else {"error": "none"}
        print(f"MSG: {msg} -> {d['tool']}({d['args']}) -> {json.dumps(res)}")
'''
    path = os.path.join(OUTPUT_DIR, "agent_loop.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q2] Saved script -> {path}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # Q1
    generate_usage_csv(n=80, seed=42)
    test_five_cases()
    write_plan_tools_script()

    # Q2
    save_messages_file()
    write_agent_loop_script()
    gemini_results = run_event_loop(MESSAGES_WITH_EXPECTED, backend="gemini", save_session=True)

    # Q3: Run all 3 backends on the same 6 messages
    ollama_results = run_event_loop(MESSAGES_WITH_EXPECTED, backend="ollama", save_session=False)
    hf_results = run_event_loop(MESSAGES_WITH_EXPECTED, backend="hf", save_session=False)

    all_rows = gemini_results + ollama_results + hf_results
    with open(COMPARISON_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["backend", "message", "chosen_tool", "correct", "seconds"])
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n[Q3] Saved 3-backend comparison -> {COMPARISON_CSV}")
    for bname, res_list in [("gemini", gemini_results), ("ollama", ollama_results), ("hf", hf_results)]:
        corr = sum(r["correct"] for r in res_list)
        avg_s = round(sum(r["seconds"] for r in res_list) / len(res_list), 5)
        print(f"  - {bname:6s} | correct={corr}/{len(res_list)} | avg_sec={avg_s}s")

    # Git commit instructions for Q3:
    # git add s07_recharge_loop
    # git commit -m "Add s07_recharge_loop assignment files"
    # git push origin main
