"""drying_tools.py - Open-Meteo 24h forecast, best_drying_window, and advisory."""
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
