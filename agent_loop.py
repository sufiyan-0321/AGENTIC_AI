"""agent_loop.py - Recharge event loop with --backend gemini|ollama|hf."""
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
        m = re.search(r"(SUB\d{3})", msg.upper())
        return {"subscriber_id": m.group(1) if m else "SUB001"}
    if tool == "recommend_plan":
        mg = re.search(r"(\d+(?:\.\d+)?)\s*gb", msg.lower())
        mm = re.search(r"(\d+)\s*min", msg.lower())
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
