from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import requests
import numpy as np
from sklearn.linear_model import LinearRegression
from pydantic import BaseModel
from typing import Optional
import json
from datetime import datetime, timedelta
import os

app = FastAPI(title="Weather Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files (frontend)
if os.path.exists("../frontend"):
    app.mount("/static", StaticFiles(directory="../frontend"), name="static")


# ─── Models ──────────────────────────────────────────────────────────────────

class LocationRequest(BaseModel):
    city: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None


# ─── Helpers ─────────────────────────────────────────────────────────────────

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def geocode_city(city: str) -> dict:
    """Convert city name to lat/lon using Open-Meteo geocoding."""
    resp = requests.get(GEOCODING_URL, params={"name": city, "count": 1, "language": "en", "format": "json"})
    resp.raise_for_status()
    data = resp.json()
    if not data.get("results"):
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")
    r = data["results"][0]
    return {"lat": r["latitude"], "lon": r["longitude"], "name": r["name"], "country": r.get("country", "")}


def fetch_weather(lat: float, lon: float) -> dict:
    """Fetch current + hourly + daily weather from Open-Meteo."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": [
            "temperature_2m", "apparent_temperature", "relative_humidity_2m",
            "wind_speed_10m", "weather_code", "cloud_cover", "precipitation",
            "surface_pressure", "visibility"
        ],
        "hourly": ["temperature_2m", "precipitation_probability", "wind_speed_10m"],
        "daily": [
            "temperature_2m_max", "temperature_2m_min", "weather_code",
            "precipitation_sum", "wind_speed_10m_max", "sunrise", "sunset"
        ],
        "forecast_days": 7,
        "timezone": "auto",
        "wind_speed_unit": "mph",
    }
    resp = requests.get(WEATHER_URL, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def wmo_description(code: int) -> dict:
    """Map WMO weather code to description and emoji."""
    mapping = {
        0: ("Clear sky", "☀️"),
        1: ("Mainly clear", "🌤️"),
        2: ("Partly cloudy", "⛅"),
        3: ("Overcast", "☁️"),
        45: ("Foggy", "🌫️"),
        48: ("Icy fog", "🌫️"),
        51: ("Light drizzle", "🌧️"),
        53: ("Drizzle", "🌧️"),
        55: ("Heavy drizzle", "🌧️"),
        61: ("Slight rain", "🌧️"),
        63: ("Rain", "🌧️"),
        65: ("Heavy rain", "🌧️"),
        71: ("Slight snow", "🌨️"),
        73: ("Snow", "🌨️"),
        75: ("Heavy snow", "🌨️"),
        77: ("Snow grains", "🌨️"),
        80: ("Slight showers", "🌦️"),
        81: ("Showers", "🌦️"),
        82: ("Heavy showers", "🌦️"),
        85: ("Snow showers", "🌨️"),
        86: ("Heavy snow showers", "🌨️"),
        95: ("Thunderstorm", "⛈️"),
        96: ("Thunderstorm w/ hail", "⛈️"),
        99: ("Severe thunderstorm", "⛈️"),
    }
    return {"description": mapping.get(code, ("Unknown", "❓"))[0], "emoji": mapping.get(code, ("Unknown", "❓"))[1]}


def predict_temperatures(daily_max: list, daily_min: list) -> dict:
    """
    Simple Linear Regression to predict next 3 days beyond the 7-day forecast.
    Uses day index as feature, temperature as target.
    """
    n = len(daily_max)
    X = np.arange(n).reshape(-1, 1)
    model_max = LinearRegression()
    model_min = LinearRegression()
    model_max.fit(X, daily_max)
    model_min.fit(X, daily_min)
    future_X = np.arange(n, n + 3).reshape(-1, 1)
    pred_max = model_max.predict(future_X).tolist()
    pred_min = model_min.predict(future_X).tolist()
    return {
        "predicted_max": [round(v, 1) for v in pred_max],
        "predicted_min": [round(v, 1) for v in pred_min],
        "trend": "warming" if model_max.coef_[0] > 0.3 else "cooling" if model_max.coef_[0] < -0.3 else "stable",
        "slope": round(float(model_max.coef_[0]), 3),
    }


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/")
def serve_frontend():
    if os.path.exists("../frontend/index.html"):
        return FileResponse("../frontend/index.html")
    return {"message": "Weather Prediction API is running. Use /docs for API reference."}


@app.get("/api/weather")
def get_weather(city: Optional[str] = None, lat: Optional[float] = None, lon: Optional[float] = None):
    """
    Main endpoint. Pass ?city=London or ?lat=51.5&lon=-0.12
    Returns current conditions, 7-day forecast, and ML-based predictions.
    """
    location_info = {}
    if city:
        location_info = geocode_city(city)
        lat, lon = location_info["lat"], location_info["lon"]
    elif lat is not None and lon is not None:
        location_info = {"lat": lat, "lon": lon, "name": f"{lat:.2f}°, {lon:.2f}°", "country": "Unknown"}
    else:
        raise HTTPException(status_code=400, detail="Provide ?city=Name or ?lat=X&lon=Y")

    raw = fetch_weather(lat, lon)

    # ── Current weather ──
    cur = raw["current"]
    wcode = cur["weather_code"]
    winfo = wmo_description(wcode)
    current = {
        "temperature": round(cur["temperature_2m"], 1),
        "feels_like": round(cur["apparent_temperature"], 1),
        "humidity": cur["relative_humidity_2m"],
        "wind_speed": round(cur["wind_speed_10m"], 1),
        "cloud_cover": cur["cloud_cover"],
        "precipitation": cur["precipitation"],
        "pressure": cur["surface_pressure"],
        "visibility": cur.get("visibility", None),
        "description": winfo["description"],
        "emoji": winfo["emoji"],
        "time": cur["time"],
    }

    # ── Daily forecast ──
    daily_raw = raw["daily"]
    days = []
    for i in range(len(daily_raw["time"])):
        code = daily_raw["weather_code"][i]
        wi = wmo_description(code)
        days.append({
            "date": daily_raw["time"][i],
            "temp_max": round(daily_raw["temperature_2m_max"][i], 1),
            "temp_min": round(daily_raw["temperature_2m_min"][i], 1),
            "description": wi["description"],
            "emoji": wi["emoji"],
            "precip_sum": round(daily_raw["precipitation_sum"][i], 1),
            "wind_max": round(daily_raw["wind_speed_10m_max"][i], 1),
            "sunrise": daily_raw["sunrise"][i],
            "sunset": daily_raw["sunset"][i],
        })

    # ── Hourly (next 24h) ──
    hourly_raw = raw["hourly"]
    now_str = raw["current"]["time"][:13]  # "YYYY-MM-DDTHH"
    hourly = []
    found = False
    for i, t in enumerate(hourly_raw["time"]):
        if t.startswith(now_str):
            found = True
        if found:
            hourly.append({
                "time": t,
                "temp": round(hourly_raw["temperature_2m"][i], 1),
                "precip_prob": hourly_raw["precipitation_probability"][i],
                "wind": round(hourly_raw["wind_speed_10m"][i], 1),
            })
            if len(hourly) >= 24:
                break

    # ── ML Predictions ──
    maxes = [d["temp_max"] for d in days]
    mins = [d["temp_min"] for d in days]
    predictions = predict_temperatures(maxes, mins)

    # Add future dates
    last_date = datetime.strptime(days[-1]["date"], "%Y-%m-%d")
    predictions["dates"] = [
        (last_date + timedelta(days=i+1)).strftime("%Y-%m-%d")
        for i in range(3)
    ]

    return {
        "location": location_info,
        "timezone": raw.get("timezone", ""),
        "current": current,
        "hourly": hourly,
        "daily": days,
        "predictions": predictions,
        "units": {
            "temperature": "°C",
            "wind_speed": "mph",
            "precipitation": "mm",
            "pressure": "hPa",
            "visibility": "m",
        }
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
