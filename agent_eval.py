"""agent_eval.py - Summarizes traces.jsonl into eval_summary.csv."""
import csv
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRACES_JSONL = os.path.join(BASE_DIR, "traces.jsonl")
EVAL_SUMMARY_CSV = os.path.join(BASE_DIR, "eval_summary.csv")


def summarize():
    with open(TRACES_JSONL, "r", encoding="utf-8") as f:
        traces = [json.loads(line) for line in f if line.strip()]
    n = len(traces)
    acc = round(sum(1 for t in traces if t["exact_match"]) / n, 4)
    comp = round(sum(1 for t in traces if t["reached_sheet"]) / n, 4)
    avg_tc = round(sum(len(t["tool_calls"]) for t in traces) / n, 2)
    with open(EVAL_SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "value"])
        w.writeheader()
        w.writerow({"metric": "accuracy", "value": acc})
        w.writerow({"metric": "task_completion_rate", "value": comp})
        w.writerow({"metric": "avg_tool_calls_per_case", "value": avg_tc})
    print(f"accuracy={acc}, task_completion_rate={comp}, avg_tool_calls_per_case={avg_tc}")


if __name__ == "__main__":
    summarize()
