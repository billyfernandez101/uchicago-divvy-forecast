"""Save the next 48 hours of forecasts for the nine campus stations.

Run once a day by the GitHub Action in .github/workflows/save-forecast.yml.
Each run writes forecasts/YYYY-MM-DD.csv on the data branch, so forecasts can later
be compared with actual trips once Divvy publishes each month's data.
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import requests

ROOT = Path(__file__).parent  # model.txt, meta.json, stations.json, calendar.csv
TZ = "America/Chicago"
HORIZON_HOURS = 48


def get_weather_forecast():
    params = {
        "latitude": 41.789, "longitude": -87.599, "timezone": TZ, "forecast_days": 3,
        "hourly": "temperature_2m,apparent_temperature,precipitation,snowfall,"
                  "wind_speed_10m,weather_code",
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "precipitation_unit": "inch",
    }
    for attempt in range(5):
        try:
            r = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(30 * (attempt + 1))
    w = pd.DataFrame(r.json()["hourly"])
    w["hour"] = pd.to_datetime(w["time"])
    return w.drop(columns="time").rename(columns={
        "temperature_2m": "temp_f", "apparent_temperature": "feels_like_f",
        "precipitation": "precip_in", "snowfall": "snow_in", "wind_speed_10m": "wind_mph",
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="folder of the checked-out data branch")
    args = parser.parse_args()

    meta = json.loads((ROOT / "meta.json").read_text())
    stations = pd.read_json(ROOT / "stations.json")
    cal = pd.read_csv(ROOT / "calendar.csv", parse_dates=["date"])
    model = lgb.Booster(model_file=str(ROOT / "model.txt"))

    now = pd.Timestamp.now(tz=TZ).floor("h").tz_localize(None)
    w = get_weather_forecast()
    w = w[(w["hour"] >= now) & (w["hour"] < now + pd.Timedelta(hours=HORIZON_HOURS))]

    g = w.merge(stations[["campus_station"]], how="cross")
    g["date"] = g["hour"].dt.normalize()
    g = g.merge(cal, on="date", how="inner")  # drops hours past the end of the calendar
    if g.empty:
        print(f"The academic calendar ends {meta['calendar_through']}; no forecast saved. "
              "Add the new registrar dates to calendar.csv.")
        return

    g["hour_of_day"] = g["hour"].dt.hour
    g["day_of_week"] = g["hour"].dt.dayofweek
    g["is_weekend"] = (g["day_of_week"] >= 5).astype(int)
    g["month"] = g["hour"].dt.month
    g["campus_station"] = pd.Categorical(g["campus_station"], categories=meta["station_categories"])
    g["term_period"] = pd.Categorical(g["term_period"], categories=meta["term_categories"])
    g["pred"] = model.predict(g[meta["features"]])

    g["forecast_made_at"] = f"{now:%Y-%m-%d %H:00}"
    g["campus_station"] = g["campus_station"].astype(str)
    g["term_period"] = g["term_period"].astype(str)
    cols = ["forecast_made_at", "hour", "campus_station", "pred", "term_period",
            "temp_f", "feels_like_f", "precip_in", "snow_in", "wind_mph", "weather_code"]

    out_dir = Path(args.out) / "forecasts"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{now:%Y-%m-%d}.csv"
    g[cols].round({"pred": 3}).to_csv(path, index=False)
    print(f"Saved {len(g)} station-hour forecasts to {path} (times are Chicago local time)")


if __name__ == "__main__":
    main()
