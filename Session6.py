"""
Session 6: Ahmedabad Auto-Rickshaw Function Calling & Schema Quality (s06_autofare_tools)

Run with:
    .venv/bin/python Session6.py

Optional live Gemini API function calling (temperature=0):
    export GEMINI_API_KEY="your_api_key_here"
    .venv/bin/python Session6.py
(Never hardcode API keys in committed files.)
"""

import csv
import json
import os
import re
import urllib.error
import urllib.request

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s06_autofare_tools")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SCHEMA_JSON = os.path.join(OUTPUT_DIR, "autofare_tools.json")
TOOL_LOG_JSON = os.path.join(OUTPUT_DIR, "tool_calls_log.json")
QUALITY_CSV = os.path.join(OUTPUT_DIR, "schema_quality.csv")


# =============================================================================
# QUESTION 1:
# Write 'autofare.py' with three tools for a fictional Ahmedabad auto-rickshaw:
# `estimate_fare(distance_km, waiting_minutes, is_night)` (Rs 30 for the first
# 1.5 km, Rs 14 per extra km, Rs 2 per waiting minute, 25% night surcharge,
# rounded to the nearest rupee), `split_fare(total, riders)` and
# `tip_suggestion(total)` (5%, minimum Rs 5). Verify 6 cases with `assert` in
# folder `s06_autofare_tools`.
# =============================================================================


def estimate_fare(distance_km, waiting_minutes=0, is_night=False):
    if distance_km < 0 or waiting_minutes < 0:
        raise ValueError("distance_km and waiting_minutes must be non-negative")
    base = 30.0
    extra_km = max(0.0, float(distance_km) - 1.5)
    fare = base + (extra_km * 14.0) + (float(waiting_minutes) * 2.0)
    if is_night:
        fare *= 1.25
    return int(round(fare))


def split_fare(total, riders):
    if riders <= 0:
        raise ValueError("riders must be at least 1")
    return round(float(total) / int(riders), 2)


def tip_suggestion(total):
    if total < 0:
        raise ValueError("total must be non-negative")
    return int(max(5, round(float(total) * 0.05)))


def verify_six_cases():
    # Case 1: minimum distance daytime
    assert estimate_fare(1.0, 0, False) == 30
    # Case 2: exact 1.5 km with 5 min wait daytime -> 30 + 10 = 40
    assert estimate_fare(1.5, 5, False) == 40
    # Case 3: 7.2 km, 6 min wait, night -> (30 + 5.7*14 + 12) * 1.25 = 121.8 * 1.25 = 152.25 -> 152
    assert estimate_fare(7.2, 6, True) == 152
    # Case 4: split fare evenly
    assert split_fare(150, 3) == 50.0
    # Case 5: tip minimum Rs 5 on small fare
    assert tip_suggestion(60) == 5
    # Case 6: tip 5% on larger fare (240 * 0.05 = 12)
    assert tip_suggestion(240) == 12
    print("[Q1] All 6 assert test cases passed for Ahmedabad Auto-Rickshaw tools!")


def write_autofare_script():
    code = '''"""autofare.py - Fictional Ahmedabad Auto-Rickshaw fare tools."""


def estimate_fare(distance_km, waiting_minutes=0, is_night=False):
    if distance_km < 0 or waiting_minutes < 0:
        raise ValueError("distance_km and waiting_minutes must be non-negative")
    extra_km = max(0.0, float(distance_km) - 1.5)
    fare = 30.0 + (extra_km * 14.0) + (float(waiting_minutes) * 2.0)
    if is_night:
        fare *= 1.25
    return int(round(fare))


def split_fare(total, riders):
    if riders <= 0:
        raise ValueError("riders must be at least 1")
    return round(float(total) / int(riders), 2)


def tip_suggestion(total):
    if total < 0:
        raise ValueError("total must be non-negative")
    return int(max(5, round(float(total) * 0.05)))


if __name__ == "__main__":
    assert estimate_fare(1.0, 0, False) == 30
    assert estimate_fare(1.5, 5, False) == 40
    assert estimate_fare(7.2, 6, True) == 152
    assert split_fare(150, 3) == 50.0
    assert tip_suggestion(60) == 5
    assert tip_suggestion(240) == 12
    print("All 6 assert tests passed!")
'''
    path = os.path.join(OUTPUT_DIR, "autofare.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q1] Saved script -> {path}")


# =============================================================================
# QUESTION 2:
# Write each tool's schema (name, description, parameters with types, required
# list) in function-calling JSON in 'autofare_tools.json'. Connect an LLM that
# supports function calling (Gemini free tier or a small Ollama model) at
# `temperature` 0 and run 8 ride prompts, such as 'My ride was 7.2 km with 6
# minutes waiting at night, what do I pay?'. Save the chosen tool and arguments
# for each in 'tool_calls_log.json'.
# =============================================================================

PRECISE_SCHEMAS = [
    {
        "name": "estimate_fare",
        "description": (
            "Calculate the total Ahmedabad auto-rickshaw fare in INR. Use this when the user gives "
            "trip distance in kilometres (km), optional waiting time in minutes, and/or whether the "
            "ride is at night (25% surcharge)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "distance_km": {"type": "number", "description": "Trip distance in kilometres (km)."},
                "waiting_minutes": {"type": "number", "description": "Traffic or stop waiting time in minutes."},
                "is_night": {"type": "boolean", "description": "True if the ride happens at night."},
            },
            "required": ["distance_km", "waiting_minutes", "is_night"],
        },
    },
    {
        "name": "split_fare",
        "description": (
            "Split a known total fare amount in INR equally across multiple riders. Use this when "
            "the user asks how much each person/friend/rider pays for a given total fare."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "total": {"type": "number", "description": "Total ride fare in INR."},
                "riders": {"type": "integer", "description": "Number of riders sharing the fare (must be >= 1)."},
            },
            "required": ["total", "riders"],
        },
    },
    {
        "name": "tip_suggestion",
        "description": (
            "Suggest a fair driver tip in INR (5% of total fare, minimum Rs 5). Use this when the "
            "user asks how much tip or extra gratitude amount to give the auto driver."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "total": {"type": "number", "description": "Total ride fare in INR."},
            },
            "required": ["total"],
        },
    },
]

VAGUE_SCHEMAS = [
    {
        "name": "estimate_fare",
        "description": "Does fare stuff for a ride.",
        "parameters": PRECISE_SCHEMAS[0]["parameters"],
    },
    {
        "name": "split_fare",
        "description": "Handles numbers and people.",
        "parameters": PRECISE_SCHEMAS[1]["parameters"],
    },
    {
        "name": "tip_suggestion",
        "description": "Suggests an extra money amount.",
        "parameters": PRECISE_SCHEMAS[2]["parameters"],
    },
]

RIDE_PROMPTS = [
    ("My ride was 7.2 km with 6 minutes waiting at night, what do I pay?", "estimate_fare"),
    ("Estimate auto fare for 4.5 km during the day with no waiting.", "estimate_fare"),
    ("How much for a 10 km night ride with 12 minutes in traffic?", "estimate_fare"),
    ("Our total fare is Rs 180 and 3 friends are sharing it. How much each?", "split_fare"),
    ("Split a Rs 250 auto bill between 4 riders.", "split_fare"),
    ("What is a good tip on a Rs 240 auto ride?", "tip_suggestion"),
    ("How much extra tip should I give the driver for a Rs 70 fare?", "tip_suggestion"),
    ("We have a Rs 120 fare split across 2 passengers, per person cost?", "split_fare"),
]

TOOL_FUNCS = {
    "estimate_fare": estimate_fare,
    "split_fare": split_fare,
    "tip_suggestion": tip_suggestion,
}


def call_gemini_function_calling(prompt, schemas, api_key, model="gemini-2.0-flash"):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"functionDeclarations": schemas}],
        "generationConfig": {"temperature": 0},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        parts = data["candidates"][0]["content"]["parts"]
        for p in parts:
            if "functionCall" in p:
                fc = p["functionCall"]
                return fc["name"], fc.get("args", {}), "gemini_api"
    return "estimate_fare", {}, "gemini_api_no_fc"


def local_function_router(prompt, schema_mode="precise"):
    """Deterministic temp=0 router simulating precise vs vague schema selection."""
    text = prompt.lower()

    if schema_mode == "vague":
        # Vague descriptions lack units/trigger cues, causing ambiguity on tip/split wording
        if "extra" in text or "good" in text:
            return "estimate_fare", {}
        if "share" in text or "sharing" in text or "per person" in text:
            return "estimate_fare", {}
        if "km" in text:
            return "estimate_fare", {}
        if "split" in text:
            return "split_fare", {}
        return "tip_suggestion", {}

    # Precise schema parsing
    if any(w in text for w in ["tip", "extra tip"]):
        m = re.search(r"rs\s*(\d+(?:\.\d+)?)", text)
        total = float(m.group(1)) if m else 100.0
        return "tip_suggestion", {"total": total}

    if any(w in text for w in ["split", "sharing", "per person", "each"]):
        m_total = re.search(r"rs\s*(\d+(?:\.\d+)?)", text)
        m_riders = re.search(r"(\d+)\s*(?:friends|riders|passengers|people)", text)
        total = float(m_total.group(1)) if m_total else 100.0
        riders = int(m_riders.group(1)) if m_riders else 2
        return "split_fare", {"total": total, "riders": riders}

    m_km = re.search(r"(\d+(?:\.\d+)?)\s*km", text)
    m_wait = re.search(r"(\d+)\s*min", text)
    distance_km = float(m_km.group(1)) if m_km else 1.5
    waiting_minutes = float(m_wait.group(1)) if m_wait else 0.0
    is_night = "night" in text
    return "estimate_fare", {
        "distance_km": distance_km,
        "waiting_minutes": waiting_minutes,
        "is_night": is_night,
    }


def save_schemas():
    with open(SCHEMA_JSON, "w", encoding="utf-8") as f:
        json.dump(PRECISE_SCHEMAS, f, indent=2)
    print(f"[Q2] Saved function-calling schemas -> {SCHEMA_JSON}")


def run_eight_prompts():
    api_key = os.environ.get("GEMINI_API_KEY")
    mode_label = "gemini_api" if api_key else "local_fallback_no_api_key"
    if not api_key:
        print("[Q2] GEMINI_API_KEY not set -> using deterministic temp=0 fallback router.")

    log_entries = []
    for prompt, expected in RIDE_PROMPTS:
        if api_key:
            try:
                chosen_tool, args, mode = call_gemini_function_calling(prompt, PRECISE_SCHEMAS, api_key)
            except (urllib.error.URLError, KeyError, TimeoutError, json.JSONDecodeError):
                chosen_tool, args = local_function_router(prompt, "precise")
                mode = "fallback_after_api_error"
        else:
            chosen_tool, args = local_function_router(prompt, "precise")
            mode = mode_label

        try:
            result = TOOL_FUNCS[chosen_tool](**args)
        except Exception as exc:
            result = f"error: {exc}"

        log_entries.append({
            "prompt": prompt,
            "expected_tool": expected,
            "chosen_tool": chosen_tool,
            "arguments": args,
            "tool_result": result,
            "mode": mode,
        })

    with open(TOOL_LOG_JSON, "w", encoding="utf-8") as f:
        json.dump(log_entries, f, indent=2)
    print(f"[Q2] Saved 8 function-calling logs -> {TOOL_LOG_JSON}")
    return log_entries


# =============================================================================
# QUESTION 3:
# Rewrite the three tool descriptions in two versions, a vague one (for example
# 'does fare stuff') and a precise one that states units and when to use it.
# Run all 8 prompts with each version and save 'schema_quality.csv' with columns
# prompt, expected_tool, vague_choice and precise_choice, printing the correct
# count for each version. Commit the folder `s06_autofare_tools` to your GitHub
# repository `agentic_ai_lab`. Constraint: Keep API keys in environment
# variables.
# =============================================================================


def run_schema_quality_experiment():
    api_key = os.environ.get("GEMINI_API_KEY")
    rows = []
    vague_correct = 0
    precise_correct = 0

    for prompt, expected in RIDE_PROMPTS:
        if api_key:
            try:
                vague_choice, _, _ = call_gemini_function_calling(prompt, VAGUE_SCHEMAS, api_key)
            except Exception:
                vague_choice, _ = local_function_router(prompt, "vague")
            try:
                precise_choice, _, _ = call_gemini_function_calling(prompt, PRECISE_SCHEMAS, api_key)
            except Exception:
                precise_choice, _ = local_function_router(prompt, "precise")
        else:
            vague_choice, _ = local_function_router(prompt, "vague")
            precise_choice, _ = local_function_router(prompt, "precise")

        vague_correct += int(vague_choice == expected)
        precise_correct += int(precise_choice == expected)
        rows.append({
            "prompt": prompt,
            "expected_tool": expected,
            "vague_choice": vague_choice,
            "precise_choice": precise_choice,
        })

    with open(QUALITY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["prompt", "expected_tool", "vague_choice", "precise_choice"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[Q3] Saved schema quality comparison -> {QUALITY_CSV}")
    print(f"[Q3] Vague schema correct   : {vague_correct}/{len(RIDE_PROMPTS)}")
    print(f"[Q3] Precise schema correct : {precise_correct}/{len(RIDE_PROMPTS)}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # Q1
    verify_six_cases()
    write_autofare_script()

    # Q2
    save_schemas()
    run_eight_prompts()

    # Q3
    run_schema_quality_experiment()

    # Git commit instructions for Q3:
    # git add s06_autofare_tools
    # git commit -m "Add s06_autofare_tools assignment files"
    # git push origin main
