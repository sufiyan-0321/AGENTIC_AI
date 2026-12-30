"""agent_scorecard.py - Scores agent_log.csv, ml_only_log.csv, and react_trace.json."""
import json
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def score_run(log_df):
    if log_df.empty:
        return {"autonomy": 0.0, "reactivity": 0.0, "proactivity": 0.0}

    autonomy = float((log_df["triggered_by"] == "agent").mean())

    sugar_reorders = log_df[(log_df["item"] == "Sugar") & (log_df["action"] == "REORDER")]
    if any(sugar_reorders["day"].isin([12, 13])):
        reactivity = 1.0
    elif any(sugar_reorders["day"] == 14):
        reactivity = 0.5
    else:
        reactivity = 0.0

    reorders = log_df[log_df["action"] == "REORDER"]
    proactivity = 0.0 if len(reorders) == 0 else float((reorders["stock_before"] > 0).mean())

    return {
        "autonomy": round(autonomy, 3),
        "reactivity": round(reactivity, 3),
        "proactivity": round(proactivity, 3),
    }


if __name__ == "__main__":
    agent_df = pd.read_csv(os.path.join(BASE_DIR, "agent_log.csv"))
    ml_df = pd.read_csv(os.path.join(BASE_DIR, "ml_only_log.csv"))
    with open(os.path.join(BASE_DIR, "react_trace.json"), "r", encoding="utf-8") as f:
        react_df = pd.DataFrame(json.load(f))

    results = []
    for name, df in [("agent_log.csv", agent_df), ("ml_only_log.csv", ml_df), ("react_trace.json", react_df)]:
        results.append({"run": name, **score_run(df)})

    scores_df = pd.DataFrame(results)
    scores_df.to_csv(os.path.join(BASE_DIR, "agent_scores.csv"), index=False)
    print(scores_df.to_string(index=False))
