 Stratus — Weather Prediction App
A full-stack weather app with a FastAPI backend, scikit-learn ML predictions, and a
beautiful HTML + Tailwind CSS frontend.
Architecture
weather-app/
├── backend/
│ ├── main.py ← FastAPI app
│ └── requirements.txt
└── frontend/
 └── index.html ← HTML + Tailwind CSS (no build step needed)
Data Sources
Source What it provides
Open-Meteo Free, no-key weather API — current, hourly, 7-day daily
Open-Meteo Geocoding City name → lat/lon
ML Model
Algorithm: Linear Regression (scikit-learn)
Features: Day index (0–6)
Target: Daily max and min temperatures
Output: Predicted max/min temps for the next 3 days beyond the 7-day forecast
Trend detection: Coefficient of the regression line (warming / cooling / stable)
This is intentionally simple and interpretable. You can swap in Random Forest, XGBoost, or
any other regressor by replacing LinearRegression() in main.py .
Setup & Run
1. Backend
cd backend
pip install -r requirements.txt
python main.py
# Server runs at http://localhost:8000
2. Frontend
Just open frontend/index.html in your browser — no build step needed!
Note: Tailwind CSS is loaded from CDN. You need an internet connection.
API Endpoints
Method Path Description
GET /api/weather?city=London Weather by city name
GET /api/weather?lat=51.5&lon=-0.12 Weather by coordinates
GET /api/health Health check
GET /docs Interactive Swagger UI
Example Response (abbreviated)
{
 "location": { "lat": 51.5, "lon": -0.12, "name": "London", "country": "UK" },
 "current": {
 "temperature": 14.2,
 "feels_like": 12.8,
 "humidity": 72,
 "wind_speed": 10.5,
 "description": "Partly cloudy",
 "emoji": " "
 },
 "daily": [ ... ],
 "hourly": [ ... ],
 "predictions": {
 "predicted_max": [15.1, 15.8, 16.4],
 "predicted_min": [8.2, 8.5, 8.8],
 "trend": "warming",
 "dates": ["2026-02-25", "2026-02-26", "2026-02-27"]
 }
}
Features
Current conditions — temperature, feels like, humidity, wind, pressure, cloud cover,
precipitation
24-hour hourly strip with temperature bars and rain probability
7-day forecast with weather icons
ML predictions for 3 additional days using Linear Regression
Geolocation support (use your device’s current location)
Sunrise / Sunset times
 Beautiful animated dark-sky UI