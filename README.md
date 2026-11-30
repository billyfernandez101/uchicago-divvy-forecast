# UChicago Campus Divvy Forecast

Hourly forecasts of bike-share demand at the nine Divvy stations on the University of Chicago campus, based on the weather forecast and the academic calendar.

**[Live site](https://uchicago-divvy-forecast.streamlit.app/)** · **[Research paper](https://drive.google.com/file/d/1p0od1quLM9PjgpyUnBC2JtJs706KzUH6/view?usp=sharing)**

## What it does

- Forecasts how many bikes will be taken out of each campus station, hour by hour, for the next 48 hours, with a likely range for each forecast
- Shows live bike and dock counts from Divvy's real-time feed
- Projects a worst case for how many bikes a station will have left, and suggests the nearest station with bikes when one looks likely to run short
- Maps all nine stations against the official campus boundary

## Key findings

From three years of trips (November 2023 to October 2026, 302,626 trips):

- **The academic calendar matters most.** Holding weather fixed, demand during winter break is 84% lower than during a regular week of classes. Thanksgiving is 72% lower and spring break 65% lower. Most of the winter drop comes from students leaving, not from the cold.
- **Weather effects are proportional.** Rain and snow each cut demand by about 28%. Demand rises with temperature up to about 89°F (feels-like).
- **Machine learning wins, but by less than it first appears.** LightGBM beat a standard Poisson regression by 10% on mean absolute error. Adding one interaction to the regression, so each station gets its own daily pattern, closed half of that gap.
- **Forecast errors are correlated within days.** Clustering standard errors by date made confidence intervals about five times wider, which turned an apparent O-Week effect into an open question.

## How it works

**Data.** Trips come from Divvy's public monthly trip files. A station counts as on campus if it lies within 100 meters of the university's Clery Act boundary. Trips are counted per station per hour, including hours with no trips. Hourly weather comes from Open-Meteo, and the academic calendar is coded into 13 periods (classes, reading period, finals, breaks, summer quarter, O-Week, and others) from the registrar's dates.

**Models.** Four models were compared on six months they never saw during training (May to October 2026):

| Model | MAE | RMSE | Poisson deviance |
|---|---|---|---|
| Baseline (historical average) | 1.098 | 2.007 | 1.610 |
| Poisson regression | 1.017 | 1.756 | 1.363 |
| Poisson + station × hour | 0.965 | 1.663 | 1.274 |
| **LightGBM** | **0.913** | **1.596** | **1.166** |

Errors are in trips per station per hour. The site uses the LightGBM model, retrained on all three years.

**Likely ranges.** Demand varies more than a basic count model assumes (the variance is about 1.64 times the mean), so the ranges come from a negative binomial distribution with that much spread. They cover about 8 in 10 outcomes.

## Data logging

Two GitHub Actions build a dataset for checking and improving the forecasts:

- `log-status.yml` saves the bike and dock counts at each campus station every 15 minutes
- `save-forecast.yml` saves the next 48 hours of forecasts once a day

Both write to the `data` branch, so the website, which deploys from `main`, isn't redeployed every time data is saved. The saved forecasts can be compared with actual trips once Divvy publishes each month's data.

## Repository contents

| File | Purpose |
|---|---|
| `app.py` | The Streamlit website |
| `model.txt` | Trained LightGBM model |
| `meta.json` | Model features, categories, and test results |
| `calendar.csv` | Academic calendar by day |
| `stations.json` | Campus station names and locations |
| `boundary.json` | Campus boundary for the map |
| `log_status.py`, `save_forecast.py` | Scripts run by the GitHub Actions |
| `.github/workflows/` | Schedules for the GitHub Actions |
| `requirements.txt` | Python packages |

To run the site locally:

```
pip install -r requirements.txt
streamlit run app.py
```

## Maintenance

The academic calendar runs through June 5, 2027. Forecasts stop after that date until the next year's registrar dates are added to `calendar.csv`.

## Limitations

- Trips show demand that was met, not total demand. When a station is empty, people who wanted a bike aren't recorded.
- The model forecasts bikes taken out, not bikes returned, so the availability chart is a worst case.
- Undocked e-bike trips are excluded, because Divvy rounds their locations to about 1 km.
- Accuracy was measured using the weather that actually occurred, so live forecasts, which rely on weather forecasts, will be somewhat less accurate.

## Data sources

- Trip data and live station feed: [Divvy](https://divvybikes.com/system-data)
- Weather: [Open-Meteo](https://open-meteo.com) (CC BY 4.0)
- Campus boundary: University of Chicago Department of Safety & Security, Clery Act map (March 2024)

##AI Disclosure
- Built with substantial help from Claude (Anthropic), which wrote much of the code and drafted documentation under my direction. The project's scope, design decisions, and choices are my own.

Not affiliated with Divvy, Lyft, or the University of Chicago.****
