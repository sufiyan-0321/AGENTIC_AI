"""complaint_agent.py - Perceive -> Think -> Act loop for Sunrise Residency."""
import csv
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def perceive(message):
    text = message.lower()
    flat_match = re.search(r"\b([A-D]-\d{3})\b", message)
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
