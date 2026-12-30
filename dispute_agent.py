"""dispute_agent.py - State-machine UPI dispute agent."""
import enum
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dispute_tools import find_last_failed, get_refund_status, calc_refund_amount


class AgentState(enum.Enum):
    PLAN = "PLAN"
    CALL_TOOL = "CALL_TOOL"
    OBSERVE = "OBSERVE"
    ANSWER = "ANSWER"
    STOP = "STOP"


TRANSITION_TABLE = {
    AgentState.PLAN: [AgentState.CALL_TOOL, AgentState.ANSWER, AgentState.STOP],
    AgentState.CALL_TOOL: [AgentState.OBSERVE, AgentState.STOP],
    AgentState.OBSERVE: [AgentState.PLAN, AgentState.STOP],
    AgentState.ANSWER: [AgentState.STOP],
    AgentState.STOP: [],
}

TOOL_WHITELIST = {
    "find_last_failed": find_last_failed,
    "get_refund_status": get_refund_status,
    "calc_refund_amount": calc_refund_amount,
}


def run_state_machine(question, payer_id="P0007", max_steps=6):
    state = AgentState.PLAN
    step = 0
    history = []
    seen = set()
    lines = [f"Question: {question}"]
    while state != AgentState.STOP:
        if state == AgentState.PLAN:
            if step >= max_steps:
                lines.append(f"[Step {step}] PLAN -> STOP | MAX_STEPS_EXCEEDED")
                break
            if len(history) == 0:
                t, a = "find_last_failed", payer_id
            elif len(history) == 1:
                t, a = "get_refund_status", history[0]["result"]["txn_id"]
            elif len(history) == 2:
                t, a = "calc_refund_amount", history[0]["result"]["txn_id"]
            else:
                txn = history[0]["result"]["txn_id"]
                ans = f"Payer {payer_id} txn {txn}: status={history[1]['result']['refund_status']}, refund=Rs.{history[2]['result']['refund_amount_inr']:.2f}"
                lines.append(f"[Step {step}] PLAN -> ANSWER | {ans}")
                lines.append(f"[Step {step}] ANSWER -> STOP")
                state = AgentState.STOP
                continue
            step += 1
            if t not in TOOL_WHITELIST:
                lines.append(f"[Step {step}] PLAN -> STOP | UNKNOWN_TOOL_BLOCKED: {t}")
                break
            if (t, a) in seen:
                lines.append(f"[Step {step}] PLAN -> STOP | REPEATED_CALL_DETECTED: {t}({a})")
                break
            seen.add((t, a))
            lines.append(f"[Step {step}] PLAN -> CALL_TOOL | {t}({a})")
            state = AgentState.CALL_TOOL
        elif state == AgentState.CALL_TOOL:
            res = TOOL_WHITELIST[t](a)
            lines.append(f"[Step {step}] CALL_TOOL -> OBSERVE | {json.dumps(res)}")
            state = AgentState.OBSERVE
        elif state == AgentState.OBSERVE:
            history.append({"tool": t, "arg": a, "result": res})
            lines.append(f"[Step {step}] OBSERVE -> PLAN | hop {len(history)} done")
            state = AgentState.PLAN
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_state_machine("Where is the refund of payer P0007's last failed payment?"))
