"""Build data/canada_attacks.json for the D3 map (web/canada_map.html).

For every Canadian attack it adds:
  * setting      - what the person was doing, grouped (backcountry recreation, ...)
  * landcover    - MODIS MCD12Q1 (2019, IGBP) land cover around the point (5x5 km)
  * terrain      - flat / hills / mountains from elevation + local relief (Open-Meteo)
  * hiker_relevant - True / False / None (None = not enough info)

API responses are cached in data/cache_canada_env.json so re-runs are offline.

Run:  uv run python src/vis/enrich_canada.py
"""

import json
import math
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "carnivore_attacks_enriched.xlsx"
OUT = ROOT / "data" / "canada_attacks.json"
CACHE = ROOT / "data" / "cache_canada_env.json"

# Province names in the dataset -> names in data/canada_provinces.geojson
PROVINCE_NAMES = {
    "NW Territories": "Northwest Territories",
    "Yukon": "Yukon Territory",
}

# IGBP land-cover classes (MODIS LC_Type1)
IGBP = {
    1: "forest", 2: "forest", 3: "forest", 4: "forest", 5: "forest",
    6: "shrubland", 7: "shrubland", 8: "forest",  # woody savanna = 30-60 % trees
    9: "open", 10: "open", 11: "wetland", 12: "cropland/urban",
    13: "cropland/urban", 14: "cropland/urban", 15: "snow/ice/barren",
    16: "snow/ice/barren", 17: "water",
}

# Activity -> setting. Coded (numeric) activities fall back to the macro category.
BACKCOUNTRY = {
    "sport activities/hiking", "sleeping outside/tent/hut", "camping",
    "returing from latrine in campsite", "sleeping outside the tent in sleeping bag",
    "having pic-nic at campsite", "sleeping in a tent with family",
}
WILD_WORK = {
    "hunting", "hunting/poaching", "fishing/collecting crabs",
    "collecting forest products", "having a break from work in the mine",
    "other work activities",
}
SETTLEMENT = {
    "various activities at/outside home/yard/garden", "farming", "at home",
    "near home", "playing", "feeding the wolf",
}
NEUTRAL = {"walking", "dog walking", "jogging home from work", "other"}


def setting_of(row):
    act, loc = row["hum_activity"], row["location"]
    if isinstance(act, str):
        a = act.strip()
        if a in BACKCOUNTRY:
            return "backcountry recreation"
        if a in WILD_WORK:
            return "hunting / fishing / work"
        if a in SETTLEMENT:
            return "home / farm / settlement"
        if a in NEUTRAL:
            if loc == "natural habitat":
                return "walking in nature"
            if loc in ("urban area", "at/outside home/yard/garden"):
                return "home / farm / settlement"
            return "walking (setting unknown)"
    macro = row["hum_activity_macro_categories"]
    if macro == "recreational activities":
        return "recreation (unspecified)"
    if macro == "work/subsistence":
        return "hunting / fishing / work"
    if macro == "hunting/poaching":
        return "hunting / fishing / work"
    return "unknown"


# ---------------------------------------------------------------- remote data
def get_json(url, timeout=60):
    req = urllib.request.Request(url, headers={"Accept": "application/json",
                                               "User-Agent": "uni-vis-project"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def modis_landcover(lat, lon):
    url = ("https://modis.ornl.gov/rst/api/v1/MCD12Q1/subset?"
           f"latitude={lat}&longitude={lon}&band=LC_Type1"
           "&startDate=A2019001&endDate=A2019001&kmAboveBelow=2&kmLeftRight=2")
    for _ in range(3):
        try:
            return get_json(url)["subset"][0]["data"]
        except Exception as e:  # flaky API, retry
            err = e
    raise err


def ring(lat, lon, km=3.0, n=8):
    """Centre + n points on a circle of radius km."""
    pts = [(lat, lon)]
    for i in range(n):
        t = 2 * math.pi * i / n
        dlat = km / 111.0 * math.cos(t)
        dlon = km / (111.0 * math.cos(math.radians(lat))) * math.sin(t)
        pts.append((round(lat + dlat, 5), round(lon + dlon, 5)))
    return pts


def elevations(points):
    out = []
    for i in range(0, len(points), 100):
        chunk = points[i:i + 100]
        url = ("https://api.open-meteo.com/v1/elevation?"
               f"latitude={','.join(str(p[0]) for p in chunk)}"
               f"&longitude={','.join(str(p[1]) for p in chunk)}")
        while True:
            try:
                out += get_json(url)["elevation"]
                break
            except urllib.error.HTTPError as e:
                if e.code != 429:
                    raise
                print("  open-meteo rate limit, waiting 60 s")
                time.sleep(60)
    return out


def enrich_env(coords):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [c for c in coords if f"{c[0]},{c[1]}" not in cache]
    print(f"{len(coords)} points, {len(todo)} not cached")

    if todo:
        rings = {c: ring(*c) for c in todo}
        flat = [p for c in todo for p in rings[c]]
        elev = elevations(flat)
        with ThreadPoolExecutor(8) as ex:
            lcs = list(ex.map(lambda c: modis_landcover(*c), todo))
        for k, c in enumerate(todo):
            e = elev[k * 9:(k + 1) * 9]
            cache[f"{c[0]},{c[1]}"] = {"elev": e, "lc": lcs[k]}
        CACHE.write_text(json.dumps(cache))
    return cache


def classify_env(env):
    e = env["elev"]
    elev, relief = e[0], max(e) - min(e)
    if elev >= 1500 or relief >= 400:
        terrain = "mountains"
    elif relief >= 120:
        terrain = "hills"
    else:
        terrain = "flat"

    groups = [IGBP.get(v, "water") for v in env["lc"]]
    share = {g: groups.count(g) / len(groups) for g in set(groups)}
    centre = groups[len(groups) // 2]
    forest = share.get("forest", 0)
    # dominant non-water cover; forest wins if it covers >= 40 % of the window
    land = {g: s for g, s in share.items() if g != "water"} or share
    landcover = "forest" if forest >= 0.4 else max(land, key=land.get)
    return {
        "elevation_m": round(elev),
        "relief_m": round(relief),
        "terrain": terrain,
        "landcover": landcover,
        "landcover_centre": centre,
        "forest_share": round(forest, 2),
    }


def hiker_relevant(setting, env):
    if setting == "home / farm / settlement":
        return False
    wild_setting = setting in ("backcountry recreation", "walking in nature")
    if env is None:
        return True if setting == "backcountry recreation" else None
    wild_terrain = env["landcover"] == "forest" or env["terrain"] in ("hills", "mountains")
    if env["landcover"] == "cropland/urban" and not wild_setting:
        return False
    if wild_setting:
        return True if wild_terrain or setting == "backcountry recreation" else None
    return wild_terrain


def main():
    df = pd.read_excel(SRC)
    c = df[df["macro-area"] == "Canada"].copy()
    c["lat"] = pd.to_numeric(c["approx_latitude"], errors="coerce").round(5)
    c["lon"] = pd.to_numeric(c["approx_longitude"], errors="coerce").round(5)

    # drop points clearly outside Canada (data-entry errors)
    bad = c["lat"].notna() & ~(c["lat"].between(41.5, 84) & c["lon"].between(-141.5, -52))
    bad |= (c["lon"] < -95) & (c["lat"] < 48.2)  # south of the 49th parallel in the west = USA
    if bad.any():
        print("Dropping coordinates outside Canada:\n",
              c.loc[bad, ["case_id", "country", "lat", "lon"]].to_string())
        c.loc[bad, ["lat", "lon"]] = None

    coords = sorted({(r.lat, r.lon) for r in c.itertuples() if pd.notna(r.lat)})
    cache = enrich_env(coords)

    records = []
    for _, r in c.iterrows():
        env = None
        if pd.notna(r["lat"]):
            env = classify_env(cache[f"{r['lat']},{r['lon']}"])
        setting = setting_of(r)
        yr = str(r["year"])
        records.append({
            "id": int(r["case_id"]),
            "species": r["species"],
            "family": r["Family"],
            "province": PROVINCE_NAMES.get(r["country"], r["country"]),
            "year": int(yr) if yr.isdigit() else None,
            "year_label": yr,
            "month": int(r["month"]) if str(r["month"]).isdigit() else None,
            "lat": None if pd.isna(r["lat"]) else float(r["lat"]),
            "lon": None if pd.isna(r["lon"]) else float(r["lon"]),
            "place": next((str(v) for v in (r["region/administrative location"],
                                            r["closest village/town"]) if pd.notna(v)), None),
            "activity": None if pd.isna(r["hum_activity"]) else str(r["hum_activity"]),
            "setting": setting,
            "outcome": {1.0: "injury", 2.0: "fatal"}.get(r["conflict_end"]),
            "notes": None if pd.isna(r["Observations"]) else str(r["Observations"]),
            **(env or {}),
            "hiker_relevant": hiker_relevant(setting, env),
        })

    OUT.write_text(json.dumps(records, indent=1, ensure_ascii=False))
    out = pd.DataFrame(records)
    print(f"wrote {len(out)} records ({out.lat.notna().sum()} geolocated) -> {OUT}")
    print(out.setting.value_counts(dropna=False).to_string())
    print(out.groupby(["terrain", "landcover"]).size().to_string())
    print(out.hiker_relevant.value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
