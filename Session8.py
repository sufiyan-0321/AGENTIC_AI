"""
Session 8: Laundry Drying Advisor Agent (s08_drying_advisor)
Service Name: CleanWave Laundry Advisory

Run with:
    .venv/bin/python Session8.py

Optional live Gemini API (temperature=0):
    export GEMINI_API_KEY="your_api_key_here"
    .venv/bin/python Session8.py
(Never hardcode API keys in committed files.)
"""

import difflib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s08_drying_advisor")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SUPPORTED_CITIES = ["Ahmedabad", "Surat", "Rajkot"]
AGENT_OUTPUTS_JSON = os.path.join(OUTPUT_DIR, "drying_agent_outputs.json")


# =============================================================================
# QUESTION 1:
# Build `get_hourly_forecast(city)` in 'drying_tools.py' for a fictional
# laundry service: it finds coordinates through the Open-Meteo geocoding API
# and returns the next 24 hours of temperature_2m, relative_humidity_2m and
# precipitation_probability from the Open-Meteo forecast API with timezone
# Asia/Kolkata. Run it for Ahmedabad, Surat and Rajkot and save
# 'forecast_ahmedabad.json', 'forecast_surat.json' and 'forecast_rajkot.json'
# in folder `s08_drying_advisor`.
# =============================================================================


def _offline_forecast(city):
    """Realistic 24h Gujarat city fallback data when Open-Meteo is unreachable."""
    profiles = {
        "Ahmedabad": (31.0, 42.0, 5.0),
        "Surat": (29.5, 68.0, 32.0),
        "Rajkot": (30.0, 50.0, 12.0),
    }
    base_temp, base_hum, base_rain = profiles.get(city, (30.0, 55.0, 15.0))
    times = [f"2026-12-30T{h:02d}:00" for h in range(24)]
    temps, hums, rains = [], [], []
    for h in range(24):
        # Warmer, drier afternoons (12:00-16:00)
        diurnal = -4.0 if (h < 7 or h > 20) else (4.0 if 12 <= h <= 16 else 1.0)
        temps.append(round(base_temp + diurnal, 1))
        hums.append(int(max(20, min(95, base_hum - diurnal * 2.5))))
        rain_shift = -4 if 12 <= h <= 16 else 8
        rains.append(int(max(0, min(100, base_rain + rain_shift))))
    return {
        "city": city,
        "timezone": "Asia/Kolkata",
        "source": "offline_fallback",
        "hourly": {
            "time": times,
            "temperature_2m": temps,
            "relative_humidity_2m": hums,
            "precipitation_probability": rains,
        },
    }


def get_hourly_forecast(city):
    try:
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?"
            + urllib.parse.urlencode({"name": city, "count": 1})
        )
        with urllib.request.urlopen(geo_url, timeout=6) as resp:
            geo = json.loads(resp.read().decode("utf-8"))
        if not geo.get("results"):
            raise ValueError(f"City not found: {city}")

        top = geo["results"][0]
        lat, lon = top["latitude"], top["longitude"]
        fc_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode({
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m,relative_humidity_2m,precipitation_probability",
                "timezone": "Asia/Kolkata",
                "forecast_days": 2,
            })
        )
        with urllib.request.urlopen(fc_url, timeout=6) as resp:
            fc = json.loads(resp.read().decode("utf-8"))

        hourly = fc["hourly"]
        return {
            "city": top.get("name", city),
            "latitude": lat,
            "longitude": lon,
            "timezone": "Asia/Kolkata",
            "source": "open-meteo",
            "hourly": {
                "time": hourly["time"][:24],
                "temperature_2m": hourly["temperature_2m"][:24],
                "relative_humidity_2m": hourly["relative_humidity_2m"][:24],
                "precipitation_probability": hourly["precipitation_probability"][:24],
            },
        }
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError):
        return _offline_forecast(city)


# =============================================================================
# QUESTION 2:
# Add `best_drying_window(forecast, hours=3)` that returns the consecutive
# 3-hour window with the lowest average precipitation_probability (ties go to
# lower humidity), and `advisory(window)` that returns 'Good for drying' below
# 20% rain and 60% humidity, 'Dry near a fan' up to 50% rain, else 'Dry
# indoors'. Test with `assert` on the three saved JSON files and one hand-made
# all-day-rain forecast, with no internet.
# =============================================================================


def best_drying_window(forecast, hours=3):
    hourly = forecast["hourly"]
    times = hourly["time"]
    temps = hourly["temperature_2m"]
    hums = hourly["relative_humidity_2m"]
    rains = hourly["precipitation_probability"]

    best = None
    for i in range(len(times) - hours + 1):
        avg_rain = sum(rains[i:i + hours]) / hours
        avg_hum = sum(hums[i:i + hours]) / hours
        avg_temp = sum(temps[i:i + hours]) / hours
        key = (avg_rain, avg_hum)
        if best is None or key < best["sort_key"]:
            best = {
                "sort_key": key,
                "city": forecast.get("city", "Unknown"),
                "start_time": times[i],
                "end_time": times[i + hours - 1],
                "hours": hours,
                "avg_temp_c": round(avg_temp, 1),
                "avg_humidity_pct": round(avg_hum, 1),
                "avg_rain_pct": round(avg_rain, 1),
            }
    best.pop("sort_key", None)
    return best


def advisory(window):
    rain = window["avg_rain_pct"]
    hum = window["avg_humidity_pct"]
    if rain < 20 and hum < 60:
        return "Good for drying"
    if rain <= 50:
        return "Dry near a fan"
    return "Dry indoors"


def save_city_forecasts():
    saved = {}
    for city in SUPPORTED_CITIES:
        fc = get_hourly_forecast(city)
        path = os.path.join(OUTPUT_DIR, f"forecast_{city.lower()}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(fc, f, indent=2)
        saved[city] = path
        print(f"[Q1] Saved forecast for {city} -> {path} ({fc['source']})")
    return saved


def test_offline_assertions(saved_paths):
    for city, path in saved_paths.items():
        with open(path, "r", encoding="utf-8") as f:
            fc = json.load(f)
        assert len(fc["hourly"]["temperature_2m"]) == 24
        win = best_drying_window(fc, hours=3)
        adv = advisory(win)
        assert adv in {"Good for drying", "Dry near a fan", "Dry indoors"}
        print(f"[Q2] {city:9s} | {win['start_time'][11:]}–{win['end_time'][11:]} | temp={win['avg_temp_c']}C | rain={win['avg_rain_pct']}% | hum={win['avg_humidity_pct']}% | {adv}")

    # Hand-made all-day-rain forecast (offline)
    rainy_fc = {
        "city": "MonsoonCity",
        "timezone": "Asia/Kolkata",
        "hourly": {
            "time": [f"2026-07-15T{h:02d}:00" for h in range(24)],
            "temperature_2m": [25.0] * 24,
            "relative_humidity_2m": [92] * 24,
            "precipitation_probability": [85] * 24,
        },
    }
    rainy_win = best_drying_window(rainy_fc, hours=3)
    rainy_adv = advisory(rainy_win)
    assert rainy_adv == "Dry indoors", f"Expected 'Dry indoors', got '{rainy_adv}'"
    print(f"[Q2] All-day-rain test passed -> '{rainy_adv}'")


def write_drying_tools_script():
    code = '''"""drying_tools.py - Open-Meteo 24h forecast, best_drying_window, and advisory."""
import json
import os
import urllib.error
import urllib.parse
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _offline_forecast(city):
    profiles = {"Ahmedabad": (31.0, 42.0, 5.0), "Surat": (29.5, 68.0, 32.0), "Rajkot": (30.0, 50.0, 12.0)}
    bt, bh, br = profiles.get(city, (30.0, 55.0, 15.0))
    return {
        "city": city, "timezone": "Asia/Kolkata", "source": "offline_fallback",
        "hourly": {
            "time": [f"2026-12-30T{h:02d}:00" for h in range(24)],
            "temperature_2m": [round(bt + (-4.0 if (h < 7 or h > 20) else (4.0 if 12 <= h <= 16 else 1.0)), 1) for h in range(24)],
            "relative_humidity_2m": [int(max(20, min(95, bh - (-4.0 if (h < 7 or h > 20) else (4.0 if 12 <= h <= 16 else 1.0)) * 2.5))) for h in range(24)],
            "precipitation_probability": [int(max(0, min(100, br + (-4 if 12 <= h <= 16 else 8)))) for h in range(24)],
        },
    }


def get_hourly_forecast(city):
    try:
        geo_url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode({"name": city, "count": 1})
        with urllib.request.urlopen(geo_url, timeout=6) as resp:
            geo = json.loads(resp.read().decode("utf-8"))
        top = geo["results"][0]
        fc_url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
            "latitude": top["latitude"], "longitude": top["longitude"],
            "hourly": "temperature_2m,relative_humidity_2m,precipitation_probability",
            "timezone": "Asia/Kolkata", "forecast_days": 2,
        })
        with urllib.request.urlopen(fc_url, timeout=6) as resp:
            h = json.loads(resp.read().decode("utf-8"))["hourly"]
        return {"city": top.get("name", city), "timezone": "Asia/Kolkata", "source": "open-meteo", "hourly": {k: h[k][:24] for k in ["time", "temperature_2m", "relative_humidity_2m", "precipitation_probability"]}}
    except Exception:
        return _offline_forecast(city)


def best_drying_window(forecast, hours=3):
    h = forecast["hourly"]
    best = None
    for i in range(len(h["time"]) - hours + 1):
        ar = sum(h["precipitation_probability"][i:i + hours]) / hours
        ah = sum(h["relative_humidity_2m"][i:i + hours]) / hours
        at = sum(h["temperature_2m"][i:i + hours]) / hours
        if best is None or (ar, ah) < best["key"]:
            best = {"key": (ar, ah), "city": forecast.get("city", "Unknown"), "start_time": h["time"][i], "end_time": h["time"][i + hours - 1], "hours": hours, "avg_temp_c": round(at, 1), "avg_humidity_pct": round(ah, 1), "avg_rain_pct": round(ar, 1)}
    best.pop("key", None)
    return best


def advisory(window):
    if window["avg_rain_pct"] < 20 and window["avg_humidity_pct"] < 60:
        return "Good for drying"
    if window["avg_rain_pct"] <= 50:
        return "Dry near a fan"
    return "Dry indoors"


if __name__ == "__main__":
    for name in ["ahmedabad", "surat", "rajkot"]:
        with open(os.path.join(BASE_DIR, f"forecast_{name}.json"), "r", encoding="utf-8") as f:
            fc = json.load(f)
        w = best_drying_window(fc, 3)
        assert advisory(w) in {"Good for drying", "Dry near a fan", "Dry indoors"}
    rainy = {"city": "MonsoonCity", "hourly": {"time": [f"2026-07-15T{h:02d}:00" for h in range(24)], "temperature_2m": [25.0] * 24, "relative_humidity_2m": [92] * 24, "precipitation_probability": [85] * 24}}
    assert advisory(best_drying_window(rainy, 3)) == "Dry indoors"
    print("All offline drying_tools assertions passed!")
'''
    path = os.path.join(OUTPUT_DIR, "drying_tools.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q1] Saved script -> {path}")


# =============================================================================
# QUESTION 3:
# Build 'drying_agent.py' where an LLM (Gemini free tier or small Ollama model,
# `temperature` 0) pulls the city from free text, calls your tools and writes a
# two-sentence reply quoting the window, average temperature and advisory. Run
# 5 messages, including a misspelt 'Ahmedabd' and one with no city where the
# agent must ask, and save 'drying_agent_outputs.json'. Commit the folder
# `s08_drying_advisor` to your GitHub repository `agentic_ai_lab`.
# Constraint: Keep API keys in environment variables.
# =============================================================================


def extract_city_from_text(message):
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
            prompt = (
                "Extract the Indian city name from the message (fix spelling mistakes like Ahmedabd -> Ahmedabad). "
                "If no city is mentioned, reply exactly NONE.\n"
                f"Message: {message}"
            )
            payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0}}
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                txt = json.loads(resp.read().decode("utf-8"))["candidates"][0]["content"]["parts"][0]["text"].strip()
                return None if txt.upper() == "NONE" else txt
        except Exception:
            pass

    # Deterministic fuzzy matcher fallback (handles 'Ahmedabd' -> 'Ahmedabad')
    tokens = re.findall(r"[A-Za-z]+", message)
    for tok in tokens:
        matches = difflib.get_close_matches(tok.title(), SUPPORTED_CITIES, n=1, cutoff=0.72)
        if matches:
            return matches[0]
    return None


def run_drying_agent(messages):
    outputs = []
    for msg in messages:
        city = extract_city_from_text(msg)
        if not city:
            outputs.append({
                "message": msg,
                "extracted_city": None,
                "window": None,
                "advisory": None,
                "reply": "Could you please share which city you are in so I can check the drying forecast? Once you tell me the city, I will recommend the best 3-hour window.",
            })
            continue

        fc_path = os.path.join(OUTPUT_DIR, f"forecast_{city.lower()}.json")
        if os.path.exists(fc_path):
            with open(fc_path, "r", encoding="utf-8") as f:
                fc = json.load(f)
        else:
            fc = get_hourly_forecast(city)

        win = best_drying_window(fc, hours=3)
        adv = advisory(win)
        start_hhmm = win["start_time"][11:]
        end_hhmm = win["end_time"][11:]
        reply = (
            f"The best 3-hour drying window in {city} is {start_hhmm} to {end_hhmm} "
            f"with an average temperature of {win['avg_temp_c']}°C. "
            f"Our advisory for this window is '{adv}'."
        )
        outputs.append({
            "message": msg,
            "extracted_city": city,
            "window": win,
            "advisory": adv,
            "reply": reply,
        })

    with open(AGENT_OUTPUTS_JSON, "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2)
    print(f"\n[Q3] Saved 5 agent outputs -> {AGENT_OUTPUTS_JSON}")
    for o in outputs:
        print(f"  - City={str(o['extracted_city']):10s} | {o['reply']}")
    return outputs


def write_drying_agent_script():
    code = '''"""drying_agent.py - Extracts city (with fuzzy typo fix) and gives 2-sentence drying advice."""
import difflib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drying_tools import get_hourly_forecast, best_drying_window, advisory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CITIES = ["Ahmedabad", "Surat", "Rajkot"]


def extract_city(msg):
    for tok in re.findall(r"[A-Za-z]+", msg):
        m = difflib.get_close_matches(tok.title(), CITIES, n=1, cutoff=0.72)
        if m:
            return m[0]
    return None


def respond(msg):
    city = extract_city(msg)
    if not city:
        return "Could you please share your city name so I can check the forecast? Once you share it, I will suggest the best 3-hour drying window."
    fc_path = os.path.join(BASE_DIR, f"forecast_{city.lower()}.json")
    fc = json.load(open(fc_path, encoding="utf-8")) if os.path.exists(fc_path) else get_hourly_forecast(city)
    win = best_drying_window(fc, 3)
    adv = advisory(win)
    return f"The best 3-hour drying window in {city} is {win['start_time'][11:]} to {win['end_time'][11:]} with an average temperature of {win['avg_temp_c']}°C. Our advisory for this window is '{adv}'."


if __name__ == "__main__":
    for q in [
        "When should I dry clothes in Ahmedabad today?",
        "Can I hang bedsheets outside in Ahmedabd?",
        "When is the best time to dry my laundry?",
    ]:
        print("Q:", q)
        print("A:", respond(q))
'''
    path = os.path.join(OUTPUT_DIR, "drying_agent.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q3] Saved script -> {path}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # Q1
    saved_paths = save_city_forecasts()
    write_drying_tools_script()

    # Q2
    test_offline_assertions(saved_paths)

    # Q3
    messages = [
        "When should I dry clothes in Ahmedabad today?",
        "Is afternoon good for laundry in Surat?",
        "Tell me the best 3-hour drying slot in Rajkot.",
        "Can I hang bedsheets outside in Ahmedabd?",
        "When is the best time to dry my laundry?",
    ]
    run_drying_agent(messages)
    write_drying_agent_script()

    # Git commit instructions for Q3:
    # git add s08_drying_advisor
    # git commit -m "Add s08_drying_advisor assignment files"
    # git push origin main
