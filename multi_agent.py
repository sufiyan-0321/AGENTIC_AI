"""multi_agent.py - FetcherAgent -> AnalystAgent -> ReporterAgent pipeline."""
import json
import os
import pandas as pd
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FETCH_CSV = os.path.join(BASE_DIR, "diamonds_fetch.csv")
MESSAGES_JSONL = os.path.join(BASE_DIR, "agent_messages.jsonl")


class FetcherAgent:
    def run(self, task):
        cut = task["cut"]
        df = sns.load_dataset("diamonds").sample(n=2000, random_state=42)
        sub = df[df["cut"].astype(str).str.lower() == cut.lower()].copy()
        sub.to_csv(FETCH_CSV, index=False)
        return {"cut": cut, "file_path": FETCH_CSV, "row_count": int(len(sub))}


class AnalystAgent:
    def run(self, task):
        df = pd.read_csv(task["file_path"])
        return {
            "cut": task.get("cut", "Unknown"),
            "row_count": int(len(df)),
            "mean_price_by_carat_band": {
                "under_0_5": round(float(df[df["carat"] < 0.5]["price"].mean()), 2),
                "between_0_5_and_1": round(float(df[(df["carat"] >= 0.5) & (df["carat"] <= 1.0)]["price"].mean()), 2),
                "over_1": round(float(df[df["carat"] > 1.0]["price"].mean()), 2),
            },
            "pearson_corr_price_carat": round(float(df["price"].corr(df["carat"], method="pearson")), 4),
        }


class ReporterAgent:
    def run(self, task):
        s = task["stats"]
        b = s["mean_price_by_carat_band"]
        return (
            f"# Diamond Pricing Report — {s['cut']} Cut\n\n"
            f"This report summarizes {s['row_count']} {s['cut']} cut diamonds from the sampled dataset. "
            f"Mean price under half carat is {b['under_0_5']}, between half and one carat is {b['between_0_5_and_1']}, "
            f"and over one carat is {b['over_1']}. The Pearson correlation between price and carat is "
            f"{s['pearson_corr_price_carat']}."
        )


def run_pipeline(cut):
    f_res = FetcherAgent().run({"cut": cut})
    a_res = AnalystAgent().run(f_res)
    rep = ReporterAgent().run({"stats": a_res})
    out = os.path.join(BASE_DIR, f"diamond_report_{cut.lower()}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(rep + "\n")
    return a_res


if __name__ == "__main__":
    for c in ["Ideal", "Good", "Fair"]:
        print(c, "->", run_pipeline(c))
