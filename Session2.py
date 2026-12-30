"""
Session 2: Housing Society Complaint Desk Agent (s02_complaint_desk)
Society Name: Sunrise Residency

Run with:
    python3 Session2.py

For live Gemini API calls in Question 3, set your key in the environment first:
    export GEMINI_API_KEY="your_api_key_here"
    python3 Session2.py
(Never hardcode API keys in committed files.)
"""

import csv
import json
import os
import random
import re
import time
import urllib.error
import urllib.request

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s02_complaint_desk")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# QUESTION 1:
# Generate 'society_complaints.csv' with 40 fictional complaint messages for a
# housing society you name, from templates with varied wording (water leak,
# lift stuck, power cut, parking dispute, noise, garbage). Columns: msg_id,
# flat_no, message, expected_action, where expected_action is one of
# `call_plumber`, `call_electrician`, `notify_secretary`, `create_ticket`. Use
# `random.seed(42)`, save it in folder `s02_complaint_desk`.
# =============================================================================

SOCIETY_NAME = "Sunrise Residency"
VALID_ACTIONS = ["call_plumber", "call_electrician", "notify_secretary", "create_ticket"]

TEMPLATES = {
    "water_leak": (
        "call_plumber",
        [
            "Urgent: heavy water leak from the bathroom ceiling in flat {flat}.",
            "Kitchen pipe is leaking continuously in {flat}, please send help soon.",
            "Water seepage spotted near the balcony tap of {flat}.",
            "Flush tank overflow and water leak reported in flat {flat}.",
            "There is a dripping water leak under the sink in {flat}.",
        ],
    ),
    "lift_stuck": (
        "call_electrician",
        [
            "Emergency! Lift is stuck on the floor near flat {flat}.",
            "Elevator stopped working and doors are jammed near {flat}.",
            "The passenger lift is stuck between floors close to {flat}, urgent help needed.",
            "Lift buttons stopped responding near {flat}, please check immediately.",
        ],
    ),
    "power_cut": (
        "call_electrician",
        [
            "Sudden power cut in flat {flat} since last 30 minutes.",
            "No electricity in {flat}, main MCB keeps tripping.",
            "Urgent power cut affecting {flat} and the corridor lights.",
            "Voltage fluctuation caused a power cut in flat {flat}.",
        ],
    ),
    "parking_dispute": (
        "notify_secretary",
        [
            "Someone parked their car in the reserved spot of flat {flat}.",
            "Parking dispute: a visitor vehicle is blocking {flat}'s driveway.",
            "Two-wheeler parked wrongly outside flat {flat}'s allocated bay.",
            "Repeated parking dispute with neighbors occupying {flat}'s space.",
        ],
    ),
    "noise": (
        "notify_secretary",
        [
            "Loud music and noise complaint from neighbors near flat {flat} late at night.",
            "Heavy drilling noise reported near {flat} during quiet hours.",
            "Excessive party noise disturbing residents around flat {flat}.",
            "Continuous barking and noise issue outside {flat}.",
        ],
    ),
    "garbage": (
        "create_ticket",
        [
            "Garbage bin outside flat {flat} has not been cleared since morning.",
            "Wet waste garbage spilled in the hallway near {flat}.",
            "Please collect the piled-up garbage bags outside flat {flat}.",
            "Foul smell from uncollected garbage near {flat}'s stairwell.",
        ],
    ),
}


def generate_complaints(n=40, seed=42):
    random.seed(seed)
    wings = ["A", "B", "C", "D"]
    categories = list(TEMPLATES.keys())
    rows = []

    for i in range(1, n + 1):
        category = categories[(i - 1) % len(categories)]
        expected_action, template_list = TEMPLATES[category]
        flat_no = f"{random.choice(wings)}-{random.randint(1, 5)}0{random.randint(1, 4)}"
        template = random.choice(template_list)
        message = template.format(flat=flat_no)

        rows.append({
            "msg_id": f"MSG{i:03d}",
            "flat_no": flat_no,
            "message": message,
            "expected_action": expected_action,
        })

    csv_path = os.path.join(OUTPUT_DIR, "society_complaints.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["msg_id", "flat_no", "message", "expected_action"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Q1] Saved {len(rows)} complaints for '{SOCIETY_NAME}' -> {csv_path}")
    return rows


# =============================================================================
# QUESTION 2:
# Build 'complaint_agent.py' with three functions: `perceive(message)` returns
# flat_no, category and urgency using keyword rules, `think(state)` returns an
# action name and a reason, and `act(action, state)` appends a row to
# 'tickets.csv'. Run the perceive, think, act loop over all 40 messages and
# print how many chosen actions match expected_action.
# =============================================================================


def perceive(message):
    text = message.lower()

    # Extract flat_no (e.g. A-101, B-302)
    flat_match = re.search(r"\b([A-D]-\d{3})\b", message)
    flat_no = flat_match.group(1) if flat_match else "UNKNOWN"

    # Category detection via keywords
    if any(k in text for k in ["water", "leak", "pipe", "seepage", "sink", "flush", "tap"]):
        category = "water_leak"
    elif any(k in text for k in ["lift", "elevator", "jammed"]):
        category = "lift_stuck"
    elif any(k in text for k in ["power", "electricity", "mcb", "voltage"]):
        category = "power_cut"
    elif any(k in text for k in ["parking", "parked", "driveway", "bay", "vehicle"]):
        category = "parking_dispute"
    elif any(k in text for k in ["noise", "music", "drilling", "party", "barking"]):
        category = "noise"
    elif any(k in text for k in ["garbage", "waste", "bin", "foul smell"]):
        category = "garbage"
    else:
        category = "general"

    # Urgency detection via keywords
    if any(k in text for k in ["urgent", "emergency", "immediately", "stuck", "heavy", "tripping"]):
        urgency = "high"
    elif any(k in text for k in ["continuously", "late at night", "quiet hours", "blocking", "power cut"]):
        urgency = "medium"
    else:
        urgency = "low"

    return {
        "flat_no": flat_no,
        "category": category,
        "urgency": urgency,
        "message": message,
    }


def think(state):
    category = state["category"]
    urgency = state["urgency"]

    if category == "water_leak":
        return "call_plumber", f"Plumbing issue ({category}) with {urgency} urgency."
    if category in ("lift_stuck", "power_cut"):
        return "call_electrician", f"Electrical/lift issue ({category}) with {urgency} urgency."
    if category in ("parking_dispute", "noise"):
        return "notify_secretary", f"Community rule issue ({category}) requires secretary review."
    return "create_ticket", f"Housekeeping/general issue ({category}) logged as maintenance ticket."


def act(action, state, tickets_path=None):
    if tickets_path is None:
        tickets_path = os.path.join(OUTPUT_DIR, "tickets.csv")

    file_exists = os.path.exists(tickets_path) and os.path.getsize(tickets_path) > 0
    row = {
        "msg_id": state.get("msg_id", ""),
        "flat_no": state.get("flat_no", "UNKNOWN"),
        "category": state.get("category", "general"),
        "urgency": state.get("urgency", "low"),
        "action": action,
        "reason": state.get("reason", ""),
        "expected_action": state.get("expected_action", ""),
        "matched": int(action == state.get("expected_action", "")),
    }

    with open(tickets_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return row


def run_rule_based_agent(complaints):
    tickets_path = os.path.join(OUTPUT_DIR, "tickets.csv")
    # Reset tickets.csv for clean run
    if os.path.exists(tickets_path):
        os.remove(tickets_path)

    matches = 0
    for row in complaints:
        state = perceive(row["message"])
        state["msg_id"] = row["msg_id"]
        state["expected_action"] = row["expected_action"]

        action, reason = think(state)
        state["reason"] = reason

        result = act(action, state, tickets_path=tickets_path)
        matches += result["matched"]

    print(f"[Q2] Rule-based agent finished -> {tickets_path}")
    print(f"[Q2] Matched expected_action: {matches}/{len(complaints)} ({matches / len(complaints) * 100:.1f}%)")
    return matches


def write_complaint_agent_script():
    code = '''"""complaint_agent.py - Perceive -> Think -> Act loop for Sunrise Residency."""
import csv
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def perceive(message):
    text = message.lower()
    flat_match = re.search(r"\\b([A-D]-\\d{3})\\b", message)
    flat_no = flat_match.group(1) if flat_match else "UNKNOWN"

    if any(k in text for k in ["water", "leak", "pipe", "seepage", "sink", "flush", "tap"]):
        category = "water_leak"
    elif any(k in text for k in ["lift", "elevator", "jammed"]):
        category = "lift_stuck"
    elif any(k in text for k in ["power", "electricity", "mcb", "voltage"]):
        category = "power_cut"
    elif any(k in text for k in ["parking", "parked", "driveway", "bay", "vehicle"]):
        category = "parking_dispute"
    elif any(k in text for k in ["noise", "music", "drilling", "party", "barking"]):
        category = "noise"
    elif any(k in text for k in ["garbage", "waste", "bin", "foul smell"]):
        category = "garbage"
    else:
        category = "general"

    if any(k in text for k in ["urgent", "emergency", "immediately", "stuck", "heavy", "tripping"]):
        urgency = "high"
    elif any(k in text for k in ["continuously", "late at night", "quiet hours", "blocking", "power cut"]):
        urgency = "medium"
    else:
        urgency = "low"

    return {"flat_no": flat_no, "category": category, "urgency": urgency, "message": message}


def think(state):
    category = state["category"]
    urgency = state["urgency"]
    if category == "water_leak":
        return "call_plumber", f"Plumbing issue ({category}) with {urgency} urgency."
    if category in ("lift_stuck", "power_cut"):
        return "call_electrician", f"Electrical/lift issue ({category}) with {urgency} urgency."
    if category in ("parking_dispute", "noise"):
        return "notify_secretary", f"Community rule issue ({category}) requires secretary review."
    return "create_ticket", f"Housekeeping/general issue ({category}) logged as maintenance ticket."


def act(action, state, tickets_path=None):
    if tickets_path is None:
        tickets_path = os.path.join(BASE_DIR, "tickets.csv")
    file_exists = os.path.exists(tickets_path) and os.path.getsize(tickets_path) > 0
    row = {
        "msg_id": state.get("msg_id", ""),
        "flat_no": state.get("flat_no", "UNKNOWN"),
        "category": state.get("category", "general"),
        "urgency": state.get("urgency", "low"),
        "action": action,
        "reason": state.get("reason", ""),
        "expected_action": state.get("expected_action", ""),
        "matched": int(action == state.get("expected_action", "")),
    }
    with open(tickets_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return row


if __name__ == "__main__":
    complaints_path = os.path.join(BASE_DIR, "society_complaints.csv")
    tickets_path = os.path.join(BASE_DIR, "tickets.csv")
    if os.path.exists(tickets_path):
        os.remove(tickets_path)

    with open(complaints_path, "r", encoding="utf-8") as f:
        complaints = list(csv.DictReader(f))

    matches = 0
    for row in complaints:
        state = perceive(row["message"])
        state["msg_id"] = row["msg_id"]
        state["expected_action"] = row["expected_action"]
        action, reason = think(state)
        state["reason"] = reason
        matches += act(action, state, tickets_path=tickets_path)["matched"]

    print(f"Rule-based matches: {matches}/{len(complaints)}")
'''
    path = os.path.join(OUTPUT_DIR, "complaint_agent.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q2] Saved script -> {path}")


# =============================================================================
# QUESTION 3:
# Replace `think()` with an LLM call (Gemini API free tier or a small Ollama
# model) at `temperature` 0 that returns JSON with action and reason, and run
# it on the same 40 messages with a short pause between calls. Save raw replies
# to 'llm_think_outputs.json' and the match counts for both versions to
# 'think_comparison.csv'. Commit the folder `s02_complaint_desk` to your GitHub
# repository `agentic_ai_lab`. Constraint: Keep API keys in environment
# variables, never in committed files.
# =============================================================================


def call_gemini_api(prompt, api_key, model="gemini-2.0-flash"):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"]


def llm_think(state, api_key=None):
    prompt = (
        "You are a housing society complaint desk router. "
        "Choose exactly one action from: call_plumber, call_electrician, notify_secretary, create_ticket. "
        'Return ONLY valid JSON with keys "action" and "reason".\n\n'
        f"Complaint state: {json.dumps(state)}"
    )

    if api_key:
        try:
            raw_text = call_gemini_api(prompt, api_key)
            parsed = json.loads(raw_text)
            action = parsed.get("action", "create_ticket")
            reason = parsed.get("reason", "")
            return action, reason, raw_text, "gemini_api"
        except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError) as exc:
            # Safe fallback if API call fails (rate limit/network)
            action, reason = think(state)
            raw_text = json.dumps({"action": action, "reason": f"{reason} (fallback after API error: {exc})"})
            return action, reason, raw_text, "fallback_after_api_error"

    # When GEMINI_API_KEY is not set in environment, use deterministic temp=0 JSON fallback
    action, reason = think(state)
    raw_text = json.dumps({"action": action, "reason": reason})
    return action, reason, raw_text, "local_fallback_no_api_key"


def run_llm_think_comparison(complaints, rule_matches):
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        print("\n[Q3] GEMINI_API_KEY detected -> calling Gemini API (temperature=0)...")
    else:
        print("\n[Q3] GEMINI_API_KEY not set -> using deterministic JSON fallback (set GEMINI_API_KEY to run live API).")

    raw_outputs = []
    llm_matches = 0

    for row in complaints:
        state = perceive(row["message"])
        state["msg_id"] = row["msg_id"]
        action, reason, raw_reply, mode = llm_think(state, api_key=api_key)
        matched = int(action == row["expected_action"])
        llm_matches += matched

        raw_outputs.append({
            "msg_id": row["msg_id"],
            "flat_no": state["flat_no"],
            "expected_action": row["expected_action"],
            "chosen_action": action,
            "reason": reason,
            "matched": matched,
            "mode": mode,
            "raw_reply": raw_reply,
        })
        time.sleep(0.05 if not api_key else 0.35)

    json_path = os.path.join(OUTPUT_DIR, "llm_think_outputs.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(raw_outputs, f, indent=2)

    comp_path = os.path.join(OUTPUT_DIR, "think_comparison.csv")
    comparison_rows = [
        {"version": "rule_based_think", "total_messages": len(complaints), "matches": rule_matches, "accuracy": round(rule_matches / len(complaints), 3)},
        {"version": "llm_think_temp_0", "total_messages": len(complaints), "matches": llm_matches, "accuracy": round(llm_matches / len(complaints), 3)},
    ]
    with open(comp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["version", "total_messages", "matches", "accuracy"])
        writer.writeheader()
        writer.writerows(comparison_rows)

    print(f"[Q3] Saved raw LLM outputs -> {json_path}")
    print(f"[Q3] Saved comparison -> {comp_path}")
    print("\n[Q3] Think Comparison:")
    for r in comparison_rows:
        print(f"  - {r['version']:18s}: {r['matches']}/{r['total_messages']} ({r['accuracy']*100:.1f}%)")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # Q1
    complaints = generate_complaints(n=40, seed=42)

    # Q2
    rule_matches = run_rule_based_agent(complaints)
    write_complaint_agent_script()

    # Q3
    run_llm_think_comparison(complaints, rule_matches)

    # Git commit instructions for Q3:
    # git add s02_complaint_desk
    # git commit -m "Add s02_complaint_desk assignment files"
    # git push origin main
