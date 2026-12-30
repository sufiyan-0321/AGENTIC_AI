"""chain_agent.py - 3-prompt coaching chain agent using coaching_tools."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coaching_tools import MARKS_CSV, read_marks_csv, query_fees_db, get_rain_forecast
import csv


def run_batch_chain(batch="A"):
    with open(MARKS_CSV, "r", encoding="utf-8") as f:
        sids = [r["student_id"] for r in csv.DictReader(f) if r["batch"] == batch]
    plan = [
        {"step": 1, "tool": "read_marks_csv", "args": {"batch": batch}},
        {"step": 2, "tool": "query_fees_db", "args": {"batch": batch}},
    ]
    flagged = []
    for sid in sids:
        m = read_marks_csv(sid)
        fees = query_fees_db(sid)
        if m["avg_marks"] < 40 or fees["status"] == "overdue":
            flagged.append({"student_id": sid, "name": m["name"], "avg_marks": m["avg_marks"], "fees_status": fees["status"]})
    summary = "\n".join([
        f"1. Checked {len(sids)} students in Batch {batch}.",
        f"2. Flagged {len(flagged)} students for parent calls.",
        f"3. Low marks (<40): {sum(1 for s in flagged if s['avg_marks'] < 40)}.",
        f"4. Overdue fees: {sum(1 for s in flagged if s['fees_status'] == 'overdue')}.",
        f"5. Top contacts: {', '.join(s['name'] for s in flagged[:4])}.",
    ])
    return {"plan": plan, "flagged": flagged, "summary": summary}


if __name__ == "__main__":
    print(json.dumps(run_batch_chain("A"), indent=2))
