"""faulty_planner.py - Demonstrates whitelist, MAX_STEPS=6, and repeat-call guards."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dispute_tools import find_last_failed, get_refund_status, calc_refund_amount

WHITELIST = {"find_last_failed": find_last_failed, "get_refund_status": get_refund_status, "calc_refund_amount": calc_refund_amount}
MAX_STEPS = 6


def guarded_run(planner_fn):
    seen = set()
    for step in range(1, MAX_STEPS + 1):
        tool, arg = planner_fn()
        if tool not in WHITELIST:
            return f"STOP: UNKNOWN_TOOL_BLOCKED ({tool}) at step {step}"
        if (tool, arg) in seen:
            return f"STOP: REPEATED_CALL_DETECTED ({tool}({arg})) at step {step}"
        seen.add((tool, arg))
        WHITELIST[tool](arg)
    return f"STOP: MAX_STEPS_EXCEEDED ({MAX_STEPS})"


if __name__ == "__main__":
    print("Planner A:", guarded_run(lambda: ("refund_everything", "ALL")))
    print("Planner B:", guarded_run(lambda: ("find_last_failed", "P0007")))
