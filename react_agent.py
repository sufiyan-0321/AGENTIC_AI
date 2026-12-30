"""react_agent.py - Regex-parsed ReAct agent for Aavishkar 2026."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fest_tools import ticket_price, seats_left

TOOL_MAP = {"ticket_price": ticket_price, "seats_left": seats_left}
ACTION_RE = re.compile(r"Action:\s*(\w+)\[([^\]]+)\]")


def solve(qty, day, category):
    obs = []
    for step in range(1, 6):
        if len(obs) == 0:
            text = f"Thought: Need ticket price.\nAction: ticket_price[{day}, {category}]"
        elif len(obs) == 1:
            text = f"Thought: Need seats left.\nAction: seats_left[{day}, {category}]"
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
