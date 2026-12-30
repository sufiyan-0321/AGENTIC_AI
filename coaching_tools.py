"""coaching_tools.py - Tools for marks CSV, parameterised SQLite fees DB, and Open-Meteo rain."""
import csv
import json
import os
import sqlite3
import urllib.error
import urllib.parse
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MARKS_CSV = os.path.join(BASE_DIR, "coaching_marks.csv")
FEES_DB = os.path.join(BASE_DIR, "coaching.db")
SUBJECTS = ["Math", "Physics", "Chemistry", "English"]


def read_marks_csv(student_id):
    with open(MARKS_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["student_id"] == student_id:
                marks = {s: int(row[s]) for s in SUBJECTS}
                return {
                    "found": True,
                    "student_id": student_id,
                    "name": row["name"],
                    "batch": row["batch"],
                    "marks": marks,
                    "avg_marks": round(sum(marks.values()) / len(SUBJECTS), 2),
                }
    return {"found": False, "student_id": student_id, "error": "Student not found"}


def query_fees_db(student_id):
    conn = sqlite3.connect(FEES_DB)
    cur = conn.cursor()
    cur.execute(
        "SELECT student_id, name, batch, amount_due, status FROM fees WHERE student_id = ?",
        (student_id,),
    )
    row = cur.fetchone()
    conn.close()
    if row:
        return {
            "found": True,
            "student_id": row[0],
            "name": row[1],
            "batch": row[2],
            "amount_due": row[3],
            "status": row[4],
        }
    return {"found": False, "student_id": student_id, "error": "Student not found"}


def get_rain_forecast(city):
    try:
        geo_url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode({"name": city, "count": 1})
        with urllib.request.urlopen(geo_url, timeout=6) as resp:
            geo = json.loads(resp.read().decode("utf-8"))
        if not geo.get("results"):
            return {"city": city, "source": "open-meteo", "error": "City not found"}
        lat, lon = geo["results"][0]["latitude"], geo["results"][0]["longitude"]
        fc_url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
            "latitude": lat, "longitude": lon, "hourly": "precipitation_probability", "forecast_days": 1
        })
        with urllib.request.urlopen(fc_url, timeout=6) as resp:
            fc = json.loads(resp.read().decode("utf-8"))
        probs = fc.get("hourly", {}).get("precipitation_probability", [])[:6]
        return {"city": city, "source": "open-meteo", "next_6h_rain_probs": probs, "max_rain_chance_pct": max(probs) if probs else 0}
    except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
        return {"city": city, "source": "offline_fallback", "next_6h_rain_probs": [10, 15, 20, 25, 15, 10], "max_rain_chance_pct": 25, "note": exc.__class__.__name__}


if __name__ == "__main__":
    for sid in ["S001", "S005", "S006"]:
        print(sid, read_marks_csv(sid), query_fees_db(sid))
    print("Rain:", get_rain_forecast("Mumbai"))
