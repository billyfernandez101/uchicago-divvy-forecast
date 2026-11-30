"""Log live bike counts at the nine campus stations.

Run every 15 minutes by the GitHub Action in .github/workflows/log-status.yml.
Each run appends one row per station to status/YYYY-MM.csv on the data branch.
"""
import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).parent  # stations.json sits next to this script in the repo
GBFS_ROOT = "https://gbfs.lyft.com/gbfs/2.3/chi/gbfs.json"
MAX_MATCH_M = 75  # a live station must be this close to a campus station to count as a match
HEADERS = {"User-Agent": "uchicago-campus-divvy-forecast (student project)"}


def get_json(url):
    """Download JSON, retrying a few times if Divvy's feed is slow."""
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=30, headers=HEADERS)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))


def distance_m(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, [lat1, lng1, lat2, lng2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2)
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def clean(value):
    """Turn missing values into empty cells and numpy types into plain Python types."""
    if hasattr(value, "item"):
        value = value.item()
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="folder of the checked-out data branch")
    args = parser.parse_args()

    root = get_json(GBFS_ROOT)["data"]
    lang = "en" if "en" in root else next(iter(root))
    urls = {f["name"]: f["url"] for f in root[lang]["feeds"]}
    info = pd.DataFrame(get_json(urls["station_information"])["data"]["stations"])
    status = pd.DataFrame(get_json(urls["station_status"])["data"]["stations"])
    live = info.merge(status, on="station_id", suffixes=("", "_status"))

    stations = pd.read_json(ROOT / "stations.json")
    now = datetime.now(timezone.utc).replace(microsecond=0)

    rows = []
    for _, s in stations.iterrows():
        d = distance_m(s["lat"], s["lng"], live["lat"].values, live["lon"].values)
        i = int(d.argmin())
        if d[i] > MAX_MATCH_M:
            print(f"Warning: no live station within {MAX_MATCH_M} m of {s['campus_station']}")
            continue
        r = live.iloc[i]
        reported = r.get("last_reported")
        rows.append({
            "logged_at_utc": now.isoformat(),
            "campus_station": s["campus_station"],
            "station_id": r["station_id"],
            "bikes": clean(r.get("num_bikes_available")),
            "ebikes": clean(r.get("num_ebikes_available")),
            "docks": clean(r.get("num_docks_available")),
            "capacity": clean(r.get("capacity")),
            "is_renting": clean(r.get("is_renting")),
            "is_returning": clean(r.get("is_returning")),
            "last_reported_utc": (datetime.fromtimestamp(int(reported), timezone.utc).isoformat()
                                  if pd.notna(reported) else None),
        })

    out_dir = Path(args.out) / "status"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{now:%Y-%m}.csv"
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"Logged {len(rows)} stations to {path}")


if __name__ == "__main__":
    main()
