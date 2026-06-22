"""
AetherCast Weather Engine
Run: python weather_engine.py
All output files save to an "output/" folder next to this script (created automatically).
"""

import numpy as np
import pandas as pd
import json
import math
import os
import warnings
from datetime import datetime, timedelta
from scipy import stats
warnings.filterwarnings('ignore')

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

# ── Output folder = "output/" next to this script (works on Windows & Mac & Linux)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)

CITIES = [
    {"name":"Chennai",      "country":"IN","lat":13.08, "lon":80.27, "tz_offset":5.5},
    {"name":"Mumbai",       "country":"IN","lat":19.08, "lon":72.88, "tz_offset":5.5},
    {"name":"Delhi",        "country":"IN","lat":28.61, "lon":77.21, "tz_offset":5.5},
    {"name":"Bangalore",    "country":"IN","lat":12.97, "lon":77.59, "tz_offset":5.5},
    {"name":"Kolkata",      "country":"IN","lat":22.57, "lon":88.36, "tz_offset":5.5},
    {"name":"Tokyo",        "country":"JP","lat":35.69, "lon":139.69,"tz_offset":9},
    {"name":"Beijing",      "country":"CN","lat":39.91, "lon":116.39,"tz_offset":8},
    {"name":"Shanghai",     "country":"CN","lat":31.23, "lon":121.47,"tz_offset":8},
    {"name":"Dubai",        "country":"AE","lat":25.20, "lon":55.27, "tz_offset":4},
    {"name":"Singapore",    "country":"SG","lat":1.35,  "lon":103.82,"tz_offset":8},
    {"name":"Bangkok",      "country":"TH","lat":13.75, "lon":100.52,"tz_offset":7},
    {"name":"Karachi",      "country":"PK","lat":24.86, "lon":67.01, "tz_offset":5},
    {"name":"Dhaka",        "country":"BD","lat":23.81, "lon":90.41, "tz_offset":6},
    {"name":"London",       "country":"GB","lat":51.51, "lon":-0.13, "tz_offset":0},
    {"name":"Paris",        "country":"FR","lat":48.85, "lon":2.35,  "tz_offset":1},
    {"name":"Berlin",       "country":"DE","lat":52.52, "lon":13.41, "tz_offset":1},
    {"name":"Madrid",       "country":"ES","lat":40.42, "lon":-3.70, "tz_offset":1},
    {"name":"Rome",         "country":"IT","lat":41.90, "lon":12.50, "tz_offset":1},
    {"name":"Moscow",       "country":"RU","lat":55.75, "lon":37.62, "tz_offset":3},
    {"name":"Amsterdam",    "country":"NL","lat":52.37, "lon":4.90,  "tz_offset":1},
    {"name":"Stockholm",    "country":"SE","lat":59.33, "lon":18.07, "tz_offset":1},
    {"name":"Zurich",       "country":"CH","lat":47.38, "lon":8.54,  "tz_offset":1},
    {"name":"New York",     "country":"US","lat":40.71, "lon":-74.01,"tz_offset":-5},
    {"name":"Los Angeles",  "country":"US","lat":34.05, "lon":-118.24,"tz_offset":-8},
    {"name":"Chicago",      "country":"US","lat":41.88, "lon":-87.63,"tz_offset":-6},
    {"name":"Houston",      "country":"US","lat":29.76, "lon":-95.37,"tz_offset":-6},
    {"name":"Miami",        "country":"US","lat":25.77, "lon":-80.19,"tz_offset":-5},
    {"name":"Toronto",      "country":"CA","lat":43.65, "lon":-79.38,"tz_offset":-5},
    {"name":"Sao Paulo",    "country":"BR","lat":-23.55,"lon":-46.63,"tz_offset":-3},
    {"name":"Mexico City",  "country":"MX","lat":19.43, "lon":-99.13,"tz_offset":-6},
    {"name":"Buenos Aires", "country":"AR","lat":-34.61,"lon":-58.38,"tz_offset":-3},
    {"name":"Bogota",       "country":"CO","lat":4.71,  "lon":-74.07,"tz_offset":-5},
    {"name":"Lima",         "country":"PE","lat":-12.05,"lon":-77.04,"tz_offset":-5},
    {"name":"Santiago",     "country":"CL","lat":-33.46,"lon":-70.65,"tz_offset":-4},
    {"name":"Cairo",        "country":"EG","lat":30.06, "lon":31.25, "tz_offset":2},
    {"name":"Lagos",        "country":"NG","lat":6.52,  "lon":3.38,  "tz_offset":1},
    {"name":"Nairobi",      "country":"KE","lat":-1.29, "lon":36.82, "tz_offset":3},
    {"name":"Johannesburg", "country":"ZA","lat":-26.20,"lon":28.04, "tz_offset":2},
    {"name":"Casablanca",   "country":"MA","lat":33.59, "lon":-7.62, "tz_offset":1},
    {"name":"Riyadh",       "country":"SA","lat":24.69, "lon":46.72, "tz_offset":3},
    {"name":"Tehran",       "country":"IR","lat":35.69, "lon":51.42, "tz_offset":3.5},
    {"name":"Istanbul",     "country":"TR","lat":41.01, "lon":28.95, "tz_offset":3},
    {"name":"Tel Aviv",     "country":"IL","lat":32.08, "lon":34.78, "tz_offset":2},
    {"name":"Sydney",       "country":"AU","lat":-33.87,"lon":151.21,"tz_offset":11},
    {"name":"Melbourne",    "country":"AU","lat":-37.81,"lon":144.96,"tz_offset":11},
    {"name":"Auckland",     "country":"NZ","lat":-36.87,"lon":174.77,"tz_offset":13},
    {"name":"Honolulu",     "country":"US","lat":21.31, "lon":-157.86,"tz_offset":-10},
    {"name":"Reykjavik",    "country":"IS","lat":64.13, "lon":-21.94,"tz_offset":0},
    {"name":"Anchorage",    "country":"US","lat":61.22, "lon":-149.90,"tz_offset":-9},
    {"name":"Cape Town",    "country":"ZA","lat":-33.93,"lon":18.42, "tz_offset":2},
]

WEATHER_CODES = {
    0:"Clear Sky",1:"Mainly Clear",2:"Partly Cloudy",3:"Overcast",
    45:"Fog",48:"Icy Fog",51:"Light Drizzle",53:"Drizzle",55:"Heavy Drizzle",
    61:"Light Rain",63:"Rain",65:"Heavy Rain",71:"Light Snow",73:"Snow",
    75:"Heavy Snow",80:"Showers",81:"Heavy Showers",82:"Violent Showers",
    95:"Thunderstorm",96:"Thunderstorm+Hail",
}

def simulate_city_weather(city):
    rng  = np.random.default_rng(abs(int(city["lat"]*1000 + city["lon"])))
    lat  = city["lat"]
    now  = datetime.utcnow()
    doy  = now.timetuple().tm_yday
    season = math.cos(2*math.pi*(doy-172)/365) * (1 if lat >= 0 else -1)
    base_t = 30 - abs(lat)*0.55 + season*14
    if abs(lat) < 15:   base_t += 4
    if 20<lat<35 and city["lon"]>25: base_t += 5
    temp     = float(np.clip(base_t + rng.normal(0,2.5), -40, 48))
    feels    = float(temp + rng.normal(-1.5,1.5))
    humidity = int(np.clip(70 - abs(lat)*0.3 + rng.normal(0,12), 10, 98))
    wind     = float(np.clip(rng.exponential(15), 2, 80))
    gust     = float(wind * rng.uniform(1.1,1.6))
    pressure = float(np.clip(1013 + rng.normal(0,8), 960, 1040))
    vis      = float(np.clip(rng.normal(12,4), 0.5, 20))
    uv       = float(np.clip(8 - abs(lat)*0.07 + season*3 + rng.normal(0,1), 0, 14))
    precip   = float(np.clip(rng.exponential(0.3),0,15)) if humidity > 70 else 0.0
    is_day   = 1 if (6 <= int(now.hour + city["tz_offset"]) % 24 <= 20) else 0
    if precip > 3:       wc = int(rng.choice([61,63,65,80,81,95]))
    elif precip > 0:     wc = int(rng.choice([51,53,61,80]))
    elif humidity > 85:  wc = int(rng.choice([2,3,45]))
    elif humidity > 65:  wc = int(rng.choice([1,2,3]))
    else:                wc = int(rng.choice([0,0,0,1,1,2]))
    daily = {"time":[],"temperature_2m_max":[],"temperature_2m_min":[],
             "weather_code":[],"precipitation_sum":[],"precipitation_probability_max":[],
             "wind_speed_10m_max":[],"uv_index_max":[],"sunrise":[],"sunset":[]}
    base_date = now.date()
    for d in range(7):
        day_t  = temp + rng.normal(0,2) + d*rng.uniform(-0.4,0.6)
        d_prec = float(np.clip(rng.exponential(2),0,30)) if rng.random()<0.35 else 0.0
        d_date = base_date + timedelta(days=d)
        daily["time"].append(str(d_date))
        daily["temperature_2m_max"].append(round(float(day_t + rng.uniform(3,8)),1))
        daily["temperature_2m_min"].append(round(float(day_t - rng.uniform(3,8)),1))
        daily["weather_code"].append(int(rng.choice([61,63,80]) if d_prec>0 else rng.choice([0,0,1,2])))
        daily["precipitation_sum"].append(round(d_prec,2))
        daily["precipitation_probability_max"].append(int(rng.integers(0,90) if d_prec>0 else rng.integers(0,30)))
        daily["wind_speed_10m_max"].append(round(float(np.clip(rng.exponential(18),5,90)),1))
        daily["uv_index_max"].append(round(float(np.clip(uv+rng.normal(0,1),0,14)),1))
        daily["sunrise"].append(str(d_date)+"T06:00")
        daily["sunset"].append(str(d_date)+"T18:30")
    hourly = {"time":[],"temperature_2m":[],"precipitation_probability":[],"weather_code":[]}
    for h in range(24):
        htime = now.replace(minute=0,second=0,microsecond=0) + timedelta(hours=h)
        diurnal = math.sin(math.pi*(h-6)/12)*4
        hourly["time"].append(htime.strftime("%Y-%m-%dT%H:00"))
        hourly["temperature_2m"].append(round(temp+diurnal+rng.normal(0,0.5),1))
        hourly["precipitation_probability"].append(int(np.clip(humidity-40+rng.normal(0,15),0,100)))
        hourly["weather_code"].append(wc)
    return {"current":{"temperature_2m":round(temp,1),"apparent_temperature":round(feels,1),
        "weather_code":wc,"wind_speed_10m":round(wind,1),"wind_direction_10m":int(rng.integers(0,360)),
        "wind_gusts_10m":round(gust,1),"relative_humidity_2m":humidity,"precipitation":round(precip,2),
        "surface_pressure":round(pressure,1),"visibility":round(vis*1000,0),"is_day":is_day,"uv_index":round(uv,1)},
        "daily":daily,"hourly":hourly,"_simulated":True}

def fetch_or_simulate(city):
    if HAS_REQUESTS:
        try:
            url = "https://api.open-meteo.com/v1/forecast"
            params = {
                "latitude":city["lat"],"longitude":city["lon"],
                "current":"temperature_2m,apparent_temperature,weather_code,wind_speed_10m,wind_direction_10m,wind_gusts_10m,relative_humidity_2m,precipitation,surface_pressure,visibility,is_day,uv_index",
                "daily":"weather_code,temperature_2m_max,temperature_2m_min,sunrise,sunset,precipitation_probability_max,uv_index_max,precipitation_sum,wind_speed_10m_max",
                "hourly":"temperature_2m,precipitation_probability,weather_code",
                "timezone":"auto","forecast_days":7,
            }
            r = requests.get(url, params=params, timeout=10)
            r.raise_for_status()
            data = r.json()
            data["_simulated"] = False
            return data
        except Exception:
            pass
    return simulate_city_weather(city)

def build_current_df(cities, responses):
    rows = []
    for city, resp in zip(cities, responses):
        c  = resp["current"]
        wc = c.get("weather_code", 0)
        t  = float(c.get("temperature_2m", 20))
        h  = int(c.get("relative_humidity_2m", 60))
        w  = float(c.get("wind_speed_10m", 10))
        p  = float(c.get("precipitation", 0))
        rows.append({
            "city":city["name"],"country":city["country"],"lat":city["lat"],"lon":city["lon"],
            "temperature_c":round(t,1),"feels_like_c":round(float(c.get("apparent_temperature",t)),1),
            "humidity_pct":h,"wind_kmh":round(w,1),
            "wind_gust_kmh":round(float(c.get("wind_gusts_10m",w*1.3)),1),
            "wind_dir_deg":int(c.get("wind_direction_10m",0)),
            "pressure_hpa":round(float(c.get("surface_pressure",1013)),1),
            "visibility_km":round(float(c.get("visibility",10000))/1000,1),
            "precipitation_mm":round(p,2),"uv_index":round(float(c.get("uv_index",3)),1),
            "is_day":bool(c.get("is_day",1)),"weather_code":wc,
            "condition":WEATHER_CODES.get(wc,"Unknown"),
            "simulated":resp.get("_simulated",True),
            "fetched_at":datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        })
    df = pd.DataFrame(rows)
    T, H = df["temperature_c"], df["humidity_pct"]
    df["temp_f"]        = (T * 9/5 + 32).round(1)
    df["heat_index_c"]  = np.where(T>=27,(-8.78+1.61*T+2.34*H-0.146*T*H-0.0123*T**2-0.0164*H**2+0.00221*T**2*H+0.000725*T*H**2-0.000003582*T**2*H**2).round(1),T)
    df["wind_chill_c"]  = np.where(T<=10,(13.12+0.6215*T-11.37*df["wind_kmh"]**0.16+0.3965*T*df["wind_kmh"]**0.16).round(1),T)
    df["comfort_score"] = (100-np.abs(T-22)*2.5-np.abs(H-50)*0.5-df["wind_kmh"]*0.3-df["precipitation_mm"]*10).clip(0,100).round(1)
    df["climate_zone"]  = pd.cut(np.abs(df["lat"]),bins=[0,23.5,35,55,66.5,90],labels=["Tropical","Subtropical","Temperate","Subarctic","Polar"])
    return df

def build_forecast_df(cities, responses):
    rows = []
    for city, resp in zip(cities, responses):
        d = resp.get("daily", {})
        for i, date in enumerate(d.get("time",[])):
            wc = d.get("weather_code",[0]*7)[i] if i < len(d.get("weather_code",[])) else 0
            rows.append({
                "city":city["name"],"country":city["country"],"date":date,
                "day_of_week":pd.Timestamp(date).strftime("%A"),
                "temp_max_c":float(d.get("temperature_2m_max",[20]*7)[i] or 20),
                "temp_min_c":float(d.get("temperature_2m_min",[15]*7)[i] or 15),
                "precip_mm":float(d.get("precipitation_sum",[0]*7)[i] or 0),
                "precip_prob_pct":int(d.get("precipitation_probability_max",[0]*7)[i] or 0),
                "wind_max_kmh":float(d.get("wind_speed_10m_max",[10]*7)[i] or 10),
                "uv_index_max":float(d.get("uv_index_max",[3]*7)[i] or 3),
                "weather_code":wc,"condition":WEATHER_CODES.get(wc,"Unknown"),
            })
    df = pd.DataFrame(rows)
    df["temp_range_c"] = (df["temp_max_c"] - df["temp_min_c"]).round(1)
    df["temp_avg_c"]   = ((df["temp_max_c"] + df["temp_min_c"])/2).round(1)
    return df

def analyse_global(df):
    temps = df["temperature_c"].dropna().values
    winds = df["wind_kmh"].dropna().values
    press = df["pressure_hpa"].dropna().values
    hums  = df["humidity_pct"].dropna().values
    valid = df[["temperature_c","humidity_pct"]].dropna()
    corr  = np.corrcoef(valid["temperature_c"].values, valid["humidity_pct"].values)[0,1]
    counts, edges = np.histogram(temps, bins=10)
    return {
        "n_cities":int(len(df)),
        "temp_mean":round(float(np.mean(temps)),2),
        "temp_median":round(float(np.median(temps)),2),
        "temp_std":round(float(np.std(temps)),2),
        "temp_min":round(float(np.min(temps)),2),
        "temp_max":round(float(np.max(temps)),2),
        "temp_range":round(float(np.ptp(temps)),2),
        "temp_p25":round(float(np.percentile(temps,25)),2),
        "temp_p75":round(float(np.percentile(temps,75)),2),
        "temp_skew":round(float(pd.Series(temps).skew()),4),
        "temp_humidity_corr":round(float(corr),4),
        "wind_mean":round(float(np.mean(winds)),2),
        "wind_max":round(float(np.max(winds)),2),
        "wind_std":round(float(np.std(winds)),2),
        "pressure_mean":round(float(np.mean(press)),2),
        "pressure_std":round(float(np.std(press)),2),
        "humidity_mean":round(float(np.mean(hums)),2),
        "temp_histogram":{"counts":counts.tolist(),"edges":[round(e,1) for e in edges.tolist()]},
    }

def forecast_trends(forecast_df, cities):
    rows = []
    for city in cities:
        cdf = forecast_df[forecast_df["city"]==city["name"]].copy()
        if len(cdf) < 3: continue
        x = np.arange(len(cdf))
        y = cdf["temp_avg_c"].values
        slope, intercept, r, p, se = stats.linregress(x, y)
        rows.append({
            "city":city["name"],"country":city["country"],
            "slope_per_day":round(float(slope),3),
            "r_squared":round(float(r**2),4),
            "p_value":round(float(p),4),
            "trend":"warming" if slope>0.3 else "cooling" if slope<-0.3 else "stable",
            "7day_avg_temp":round(float(np.mean(y)),2),
            "7day_total_precip":round(float(cdf["precip_mm"].sum()),2),
            "7day_max_wind":round(float(cdf["wind_max_kmh"].max()),2),
            "7day_max_uv":round(float(cdf["uv_index_max"].max()),1),
        })
    return pd.DataFrame(rows)

def anomaly_detection(df):
    df = df.copy()
    valid = df["temperature_c"].dropna()
    df.loc[valid.index,"z_score"] = np.abs(stats.zscore(valid.values)).round(3)
    mean_t, std_t = df["temperature_c"].mean(), df["temperature_c"].std()
    df["is_anomaly"]   = df.get("z_score",0) > 2.0
    df["anomaly_type"] = np.where(df["temperature_c"]>mean_t+2*std_t,"extreme_heat",
                          np.where(df["temperature_c"]<mean_t-2*std_t,"extreme_cold","normal"))
    return df

def region_analysis(df):
    return df.groupby("climate_zone", observed=True).agg(
        cities=("city","count"),avg_temp_c=("temperature_c","mean"),
        avg_humidity=("humidity_pct","mean"),avg_wind_kmh=("wind_kmh","mean"),
        avg_uv=("uv_index","mean"),max_temp_c=("temperature_c","max"),
        min_temp_c=("temperature_c","min"),avg_comfort=("comfort_score","mean"),
    ).round(2).reset_index()

def run():
    print("\n" + "="*60)
    print("  AetherCast Global Weather Engine")
    print("  " + datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"))
    print("="*60)
    print("\nProcessing 50 cities...\n")

    responses = []
    for i, city in enumerate(CITIES):
        resp = fetch_or_simulate(city)
        responses.append(resp)
        tag  = "LIVE" if not resp.get("_simulated") else "SIM "
        temp = resp["current"]["temperature_2m"]
        print("  [{:02d}/50] {:18s} [{}]  {:+.1f}C".format(i+1, city["name"], tag, temp))

    print("\nBuilding DataFrames...")
    current_df  = build_current_df(CITIES, responses)
    forecast_df = build_forecast_df(CITIES, responses)
    current_df  = anomaly_detection(current_df)

    print("Running NumPy analysis...")
    gstats = analyse_global(current_df)

    print("Computing 7-day trends...")
    trend_df  = forecast_trends(forecast_df, CITIES)
    region_df = region_analysis(current_df)

    print("\n" + "="*60)
    print("  GLOBAL STATS (NumPy)")
    print("="*60)
    print("  Cities          : {}".format(gstats["n_cities"]))
    print("  Global avg temp : {:+.1f}C".format(gstats["temp_mean"]))
    print("  Std deviation   : {:.1f}C".format(gstats["temp_std"]))
    print("  Range           : {:+.1f}C  to  {:+.1f}C".format(gstats["temp_min"], gstats["temp_max"]))
    print("  Temp-Hum corr   : {:.4f}".format(gstats["temp_humidity_corr"]))
    print("  Avg wind        : {:.1f} km/h".format(gstats["wind_mean"]))
    print("  Anomalies       : {}".format(int(current_df["is_anomaly"].sum())))

    print("\n  TOP 5 HOTTEST:")
    print(current_df.nlargest(5,"temperature_c")[["city","country","temperature_c","condition"]].to_string(index=False))
    print("\n  TOP 5 COLDEST:")
    print(current_df.nsmallest(5,"temperature_c")[["city","country","temperature_c","condition"]].to_string(index=False))
    print("\n  TOP 5 MOST COMFORTABLE:")
    print(current_df.nlargest(5,"comfort_score")[["city","country","temperature_c","humidity_pct","comfort_score"]].to_string(index=False))

    generated = datetime.utcnow().strftime("%Y-%m-%d %H:%M")

    cities_list = []
    for c, (_, r) in zip(CITIES, current_df.iterrows()):
        cities_list.append({
            "name":c["name"],"country":c["country"],"lat":c["lat"],"lon":c["lon"],
            "temp":float(r["temperature_c"]),"feels":float(r["feels_like_c"]),
            "humidity":int(r["humidity_pct"]),"wind":float(r["wind_kmh"]),
            "gust":float(r["wind_gust_kmh"]),"wind_dir":int(r["wind_dir_deg"]),
            "pressure":float(r["pressure_hpa"]),"vis":float(r["visibility_km"]),
            "precip":float(r["precipitation_mm"]),"uv":float(r["uv_index"]),
            "comfort":float(r["comfort_score"]),"heat_index":float(r["heat_index_c"]),
            "condition":str(r["condition"]),"wc":int(r["weather_code"]),
            "is_day":bool(r["is_day"]),"temp_f":float(r["temp_f"]),
            "zone":str(r["climate_zone"]),"anomaly":str(r["anomaly_type"]),
            "simulated":bool(r["simulated"]),
        })

    fc_list = [{"city":str(r["city"]),"date":str(r["date"]),"day":str(r["day_of_week"]),
        "max":float(r["temp_max_c"]),"min":float(r["temp_min_c"]),"avg":float(r["temp_avg_c"]),
        "precip":float(r["precip_mm"]),"precip_prob":int(r["precip_prob_pct"]),
        "wind":float(r["wind_max_kmh"]),"uv":float(r["uv_index_max"]),
        "condition":str(r["condition"]),"wc":int(r["weather_code"]),
    } for _, r in forecast_df.iterrows()]

    tr_list = [{"city":str(r["city"]),"slope":float(r["slope_per_day"]),"trend":str(r["trend"]),
        "avg_temp":float(r["7day_avg_temp"]),"total_precip":float(r["7day_total_precip"]),"r2":float(r["r_squared"]),
    } for _, r in trend_df.iterrows()]

    rg_list = [{"zone":str(r["climate_zone"]),"cities":int(r["cities"]),
        "avg_temp":float(r["avg_temp_c"]),"avg_humidity":float(r["avg_humidity"]),
        "avg_wind":float(r["avg_wind_kmh"]),"avg_uv":float(r["avg_uv"]),
        "max_temp":float(r["max_temp_c"]),"min_temp":float(r["min_temp_c"]),
        "avg_comfort":float(r["avg_comfort"]),
    } for _, r in region_df.iterrows()]

    # Save CSV and JSON
    current_df.to_csv(os.path.join(OUT, "current_weather.csv"),  index=False)
    forecast_df.to_csv(os.path.join(OUT, "forecast_7day.csv"),   index=False)
    trend_df.to_csv(os.path.join(OUT, "trend_analysis.csv"),     index=False)
    region_df.to_csv(os.path.join(OUT, "regional_stats.csv"),    index=False)
    with open(os.path.join(OUT, "global_stats.json"), "w") as f:
        json.dump(gstats, f, indent=2)

    # Build and save HTML dashboard
    CJ = json.dumps(cities_list)
    FJ = json.dumps(fc_list)
    TJ = json.dumps(tr_list)
    RJ = json.dumps(rg_list)
    GJ = json.dumps(gstats)

    html = open(os.path.join(os.path.dirname(__file__), "dashboard_template.html")).read() if False else ""

    html = (
'<!DOCTYPE html><html lang="en"><head>'
'<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
'<title>AetherCast - Global Weather Analytics</title>'
'<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=DM+Serif+Display&display=swap" rel="stylesheet">'
'<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></sc' + 'ript>'
'<style>'
':root{--bg:#0a0e1a;--glass:rgba(255,255,255,.06);--border:rgba(255,255,255,.12);--text:rgba(255,255,255,.92);--muted:rgba(255,255,255,.45);--accent:#38bdf8;--green:#34d399;--hot:#f97316;--cold:#93c5fd;--r:16px;}'
'*{margin:0;padding:0;box-sizing:border-box;} body{font-family:Outfit,sans-serif;background:var(--bg);color:var(--text);}'
'.app{max-width:1400px;margin:0 auto;padding:20px;}'
'.hdr{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:24px;}'
'.brand{font-family:"DM Serif Display",serif;font-size:30px;} .sub{font-size:11px;color:var(--muted);letter-spacing:2px;margin-top:3px;}'
'.hb{display:flex;gap:10px;align-items:center;flex-wrap:wrap;}'
'.bdg{padding:5px 14px;border-radius:50px;font-size:11px;border:1px solid var(--border);background:var(--glass);color:var(--muted);display:flex;align-items:center;gap:5px;}'
'.lv{border-color:var(--green)!important;color:var(--green)!important;}'
'.dot{width:6px;height:6px;border-radius:50%;background:var(--green);animation:p 1.5s infinite;}'
'@keyframes p{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(1.4)}}'
'.gl{background:var(--glass);border:1px solid var(--border);border-radius:var(--r);backdrop-filter:blur(20px);box-shadow:0 8px 32px rgba(0,0,0,.3);transition:all .3s;}'
'.gl:hover{box-shadow:0 16px 48px rgba(0,0,0,.4);}'
'.g2{display:grid;grid-template-columns:1.5fr 1fr;gap:16px;margin-bottom:16px;}'
'.g3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;margin-bottom:16px;}'
'.g4{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px;}'
'@media(max-width:900px){.g2,.g3,.g4{grid-template-columns:1fr;}}'
'.gs{display:grid;grid-template-columns:repeat(8,1fr);gap:12px;margin-bottom:16px;}'
'@media(max-width:1100px){.gs{grid-template-columns:repeat(4,1fr);}}'
'@media(max-width:600px){.gs{grid-template-columns:repeat(2,1fr);}}'
'.st{padding:16px 14px;text-align:center;} .sv{font-size:20px;font-weight:600;margin:6px 0 2px;} .sl{font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:1.5px;} .ss{font-size:11px;color:var(--accent);margin-top:2px;}'
'.sec{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:2px;margin-bottom:12px;display:flex;align-items:center;gap:8px;}'
'.sec::after{content:"";flex:1;height:1px;background:var(--border);}'
'.cc{padding:20px;} .cw{position:relative;height:200px;} .ct2{height:260px;} .ctitle{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:1.5px;margin-bottom:14px;}'
'.tw{overflow-x:auto;margin-bottom:16px;}'
'.tbl{width:100%;border-collapse:collapse;font-size:13px;}'
'.tbl th{text-align:left;padding:10px 12px;font-size:10px;text-transform:uppercase;letter-spacing:1.5px;color:var(--muted);border-bottom:1px solid var(--border);cursor:pointer;white-space:nowrap;}'
'.tbl th:hover{color:var(--accent);} .tbl td{padding:10px 12px;border-bottom:1px solid rgba(255,255,255,.04);white-space:nowrap;}'
'.tbl tr:hover td{background:rgba(255,255,255,.03);}'
'.xh{color:#f97316;font-weight:600;} .xw{color:#fbbf24;} .xc{color:#60d0ff;} .xk{color:#93c5fd;font-weight:600;}'
'.ah{background:rgba(249,115,22,.15);color:#fb923c;padding:2px 8px;border-radius:50px;font-size:10px;}'
'.ac{background:rgba(147,197,253,.15);color:#93c5fd;padding:2px 8px;border-radius:50px;font-size:10px;}'
'.ctrl{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin-bottom:14px;}'
'.sb{display:flex;align-items:center;gap:8px;background:var(--glass);border:1px solid var(--border);border-radius:50px;padding:9px 16px;min-width:220px;}'
'.sb input{background:none;border:none;outline:none;color:var(--text);font-family:Outfit,sans-serif;font-size:13px;width:100%;}'
'.sb input::placeholder{color:var(--muted);}'
'.fb{padding:8px 16px;border-radius:50px;font-size:12px;cursor:pointer;background:var(--glass);border:1px solid var(--border);color:var(--muted);font-family:Outfit,sans-serif;transition:.3s;}'
'.fb:hover,.act{background:var(--accent)!important;border-color:var(--accent)!important;color:#000!important;font-weight:600;}'
'.dp{padding:24px;margin-bottom:16px;display:none;} .dp.show{display:block;animation:fi .4s ease;}'
'@keyframes fi{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}'
'.dg{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin-top:16px;}'
'@media(max-width:900px){.dg{grid-template-columns:repeat(3,1fr);}}'
'.dm{text-align:center;padding:14px;background:rgba(255,255,255,.04);border-radius:12px;}'
'.dv{font-size:20px;font-weight:600;} .dl{font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:1px;margin-top:4px;}'
'.fs{display:flex;gap:10px;overflow-x:auto;padding:4px 4px 8px;margin-bottom:16px;}'
'.fcard{flex-shrink:0;width:100px;padding:14px 10px;text-align:center;border-radius:14px;transition:.3s;cursor:pointer;}'
'.fcard:hover{transform:translateY(-4px);background:rgba(255,255,255,.08);}'
'.fn{font-size:10px;color:var(--muted);text-transform:uppercase;margin-bottom:8px;}'
'.fi{font-size:24px;margin-bottom:6px;} .fth{font-size:16px;font-weight:600;} .ftl{font-size:12px;color:var(--muted);margin-top:2px;} .ftp{font-size:10px;color:var(--accent);margin-top:4px;}'
'.rg{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:16px;}'
'@media(max-width:900px){.rg{grid-template-columns:repeat(2,1fr);}}'
'.rc{padding:18px;} .rn{font-size:13px;font-weight:600;margin-bottom:12px;color:var(--accent);}'
'.rr{display:flex;justify-content:space-between;font-size:12px;margin-bottom:6px;color:var(--muted);} .rr span{color:var(--text);font-weight:500;}'
'.ub{padding:7px 14px;border-radius:50px;font-size:12px;background:var(--glass);border:1px solid var(--border);color:var(--muted);cursor:pointer;font-family:Outfit,sans-serif;}'
'.au{color:var(--accent);font-weight:600;}'
'footer{text-align:center;padding:20px 0;font-size:11px;color:var(--muted);}'
'</style></head><body><div class="app">'

'<div class="hdr"><div><div class="brand">&#127758; AetherCast</div>'
'<div class="sub">Global Weather Analytics &middot; NumPy + Pandas</div></div>'
'<div class="hb">'
'<div class="bdg lv"><span class="dot"></span>Live Pipeline</div>'
'<div class="bdg">&#128197; ' + generated[:10] + '</div>'
'<div class="bdg">&#127961; 50 Cities</div>'
'<div class="bdg">&#128013; NumPy + Pandas + SciPy</div>'
'<div class="ub" onclick="tu()">&#176;<span id="uc" class="au">C</span>/&#176;<span id="uf">F</span></div>'
'</div></div>'

'<div class="sec">&#128202; Global Statistics</div>'
'<div class="gs" id="tiles"></div>'

'<div class="g2">'
'<div class="gl cc"><div class="ctitle">&#127777; Temperature Distribution</div><div class="cw ct2"><canvas id="hc"></canvas></div></div>'
'<div class="gl cc"><div class="ctitle">&#127757; Climate Zone Radar</div><div class="cw ct2"><canvas id="zc"></canvas></div></div>'
'</div>'
'<div class="g3">'
'<div class="gl cc"><div class="ctitle">&#128167; Humidity vs Temperature</div><div class="cw"><canvas id="sc"></canvas></div></div>'
'<div class="gl cc"><div class="ctitle">&#128168; Wind Distribution</div><div class="cw"><canvas id="wc"></canvas></div></div>'
'<div class="gl cc"><div class="ctitle">&#128200; 7-Day Trend Slopes</div><div class="cw"><canvas id="tc"></canvas></div></div>'
'</div>'

'<div class="sec">&#127961; All 50 Cities</div>'
'<div class="ctrl">'
'<div class="sb"><input type="text" id="srch" placeholder="Search city or country..." oninput="ft()"></div>'
'<button class="fb act" onclick="sf(\'all\',this)">All (50)</button>'
'<button class="fb" onclick="sf(\'hot\',this)">&#128293; Hot</button>'
'<button class="fb" onclick="sf(\'cold\',this)">&#129398; Cold</button>'
'<button class="fb" onclick="sf(\'rain\',this)">&#127783; Rain</button>'
'<button class="fb" onclick="sf(\'anomaly\',this)">&#9888; Anomaly</button>'
'<button class="fb" onclick="sf(\'comfort\',this)">&#128522; Comfortable</button>'
'</div>'
'<div class="gl tw"><table class="tbl"><thead><tr>'
'<th onclick="sb2(\'name\')">City</th><th>Country</th>'
'<th onclick="sb2(\'temp\')">Temp &#8597;</th><th>Feels Like</th>'
'<th onclick="sb2(\'humidity\')">Humidity &#8597;</th><th onclick="sb2(\'wind\')">Wind &#8597;</th>'
'<th>Pressure</th><th onclick="sb2(\'uv\')">UV &#8597;</th>'
'<th onclick="sb2(\'comfort\')">Comfort &#8597;</th><th>Condition</th><th>Anomaly</th>'
'</tr></thead><tbody id="tbody"></tbody></table></div>'

'<div class="gl dp" id="dpanel">'
'<div style="display:flex;justify-content:space-between;">'
'<div><div style="font-family:\'DM Serif Display\',serif;font-size:28px;" id="dpn"></div>'
'<div style="font-size:13px;color:var(--muted);margin-top:4px;" id="dpc"></div></div>'
'<button class="fb" onclick="cd()">&#10005; Close</button></div>'
'<div class="dg" id="dpm"></div>'
'<div style="margin-top:16px;"><div class="sec">7-Day Forecast</div><div class="fs" id="dpf"></div></div>'
'<div><div class="sec">Trend Chart</div><div style="height:150px;"><canvas id="dpch"></canvas></div></div>'
'</div>'

'<div class="sec">&#127757; By Climate Zone</div>'
'<div class="rg" id="rg"></div>'

'<div class="g4">'
'<div class="gl cc"><div class="ctitle">&#128293; Top 10 Hottest</div><div class="cw"><canvas id="hot"></canvas></div></div>'
'<div class="gl cc"><div class="ctitle">&#129398; Top 10 Coldest</div><div class="cw"><canvas id="cold"></canvas></div></div>'
'</div><div class="g4">'
'<div class="gl cc"><div class="ctitle">&#128168; Top 10 Windiest</div><div class="cw"><canvas id="wnd"></canvas></div></div>'
'<div class="gl cc"><div class="ctitle">&#128522; Top 10 Comfortable</div><div class="cw"><canvas id="cft"></canvas></div></div>'
'</div>'
'<footer>AetherCast &middot; NumPy + Pandas + SciPy &middot; Open-Meteo API &middot; ' + generated + ' UTC</footer>'
'</div>'
'<sc'+'ript>'
'const CI=' + CJ + ';const FC=' + FJ + ';const TR=' + TJ + ';const RG=' + RJ + ';const GS=' + GJ + ';'
+
r"""
const WI={0:'☀️',1:'🌤️',2:'⛅',3:'☁️',45:'🌫️',51:'🌦️',53:'🌦️',55:'🌧️',61:'🌧️',63:'🌧️',65:'🌧️',71:'🌨️',73:'❄️',75:'❄️',80:'🌦️',81:'🌧️',82:'⛈️',95:'⛈️',96:'⛈️'};
const FL={IN:'🇮🇳',JP:'🇯🇵',CN:'🇨🇳',AE:'🇦🇪',SG:'🇸🇬',TH:'🇹🇭',PK:'🇵🇰',BD:'🇧🇩',GB:'🇬🇧',FR:'🇫🇷',DE:'🇩🇪',ES:'🇪🇸',IT:'🇮🇹',RU:'🇷🇺',NL:'🇳🇱',SE:'🇸🇪',CH:'🇨🇭',US:'🇺🇸',CA:'🇨🇦',BR:'🇧🇷',MX:'🇲🇽',AR:'🇦🇷',CO:'🇨🇴',PE:'🇵🇪',CL:'🇨🇱',EG:'🇪🇬',NG:'🇳🇬',KE:'🇰🇪',ZA:'🇿🇦',MA:'🇲🇦',SA:'🇸🇦',IR:'🇮🇷',TR:'🇹🇷',IL:'🇮🇱',AU:'🇦🇺',NZ:'🇳🇿',IS:'🇮🇸'};
let iC=true,aF='all',sC='temp',sA=false,dpCh=null;
const toF=c=>(c*9/5+32).toFixed(1);
const fT=c=>iC?c.toFixed(1)+'°C':toF(c)+'°F';
const cT=t=>t>30?'xh':t>18?'xw':t>5?'':t>0?'xc':'xk';
const wD=d=>{const a=['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW'];return a[Math.round(d/22.5)%16];};
const G={color:'rgba(255,255,255,.05)',drawBorder:false},TK={color:'rgba(255,255,255,.4)',font:{size:10}},TP={backgroundColor:'rgba(0,0,0,.75)',titleFont:{size:11},bodyFont:{size:11}};

function tu(){iC=!iC;document.getElementById('uc').className=iC?'au':'';document.getElementById('uf').className=!iC?'au':'';rSt();rTbl();}

function rSt(){
  const hot=CI.reduce((a,b)=>b.temp>a.temp?b:a),cold=CI.reduce((a,b)=>b.temp<a.temp?b:a);
  const tl=[
    {l:'Global Avg Temp',v:fT(GS.temp_mean),s:'sigma = '+fT(GS.temp_std)},
    {l:'Hottest City',v:fT(GS.temp_max),s:hot.name},
    {l:'Coldest City',v:fT(GS.temp_min),s:cold.name},
    {l:'Avg Wind',v:GS.wind_mean.toFixed(1)+' km/h',s:'Max '+GS.wind_max.toFixed(0)+' km/h'},
    {l:'Avg Pressure',v:GS.pressure_mean.toFixed(0)+' hPa',s:'std '+GS.pressure_std.toFixed(1)},
    {l:'Avg Humidity',v:GS.humidity_mean.toFixed(0)+'%',s:'Corr: '+GS.temp_humidity_corr},
    {l:'Temp IQR',v:fT(GS.temp_p25)+' to '+fT(GS.temp_p75),s:'25th to 75th pctile'},
    {l:'Anomalies',v:CI.filter(c=>c.anomaly!=='normal').length,s:'Z-score > 2.0'}
  ];
  document.getElementById('tiles').innerHTML=tl.map(t=>`<div class="gl st"><div class="sl">${t.l}</div><div class="sv">${t.v}</div><div class="ss">${t.s}</div></div>`).join('');
}
function gF(){
  let d=[...CI];
  const q=document.getElementById('srch').value.toLowerCase();
  if(q) d=d.filter(c=>c.name.toLowerCase().includes(q)||c.country.toLowerCase().includes(q));
  if(aF==='hot') d=d.filter(c=>c.temp>30);
  if(aF==='cold') d=d.filter(c=>c.temp<5);
  if(aF==='rain') d=d.filter(c=>c.precip>0);
  if(aF==='anomaly') d=d.filter(c=>c.anomaly!=='normal');
  if(aF==='comfort') d=d.filter(c=>c.comfort>70);
  d.sort((a,b)=>{const va=a[sC]??'',vb=b[sC]??'';return sA?(va>vb?1:-1):(va<vb?1:-1);});
  return d;
}
function rTbl(){
  document.getElementById('tbody').innerHTML=gF().map(c=>`
    <tr onclick="sD('${c.name}')" style="cursor:pointer">
      <td>${FL[c.country]||''} <b>${c.name}</b></td><td>${c.country}</td>
      <td class="${cT(c.temp)}">${fT(c.temp)}</td>
      <td style="color:var(--muted)">${fT(c.feels)}</td>
      <td>${c.humidity}%</td><td>${c.wind.toFixed(1)} km/h ${wD(c.wind_dir)}</td>
      <td style="color:var(--muted)">${c.pressure.toFixed(0)} hPa</td>
      <td>${c.uv.toFixed(1)}</td>
      <td><div style="display:flex;align-items:center;gap:5px;"><div style="flex:1;height:4px;background:rgba(255,255,255,.1);border-radius:2px;overflow:hidden"><div style="height:100%;width:${c.comfort}%;background:linear-gradient(90deg,#34d399,#60d0ff);border-radius:2px;"></div></div><span style="font-size:11px;color:var(--muted)">${c.comfort.toFixed(0)}</span></div></td>
      <td>${WI[c.wc]||'?'} ${c.condition}</td>
      <td>${c.anomaly==='extreme_heat'?'<span class="ah">Hot</span>':c.anomaly==='extreme_cold'?'<span class="ac">Cold</span>':''}</td>
    </tr>`).join('');
}
function ft(){rTbl();}
function sf(f,b){aF=f;document.querySelectorAll('.fb').forEach(x=>x.classList.remove('act'));b.classList.add('act');rTbl();}
function sb2(c){if(sC===c)sA=!sA;else{sC=c;sA=false;}rTbl();}

function sD(name){
  const c=CI.find(x=>x.name===name);if(!c)return;
  const p=document.getElementById('dpanel');p.classList.add('show');p.scrollIntoView({behavior:'smooth',block:'nearest'});
  document.getElementById('dpn').textContent=(FL[c.country]||'')+' '+c.name+', '+c.country;
  document.getElementById('dpc').textContent=(WI[c.wc]||'')+' '+c.condition+(c.is_day?' Day':' Night')+(c.simulated?' [Simulated]':' [Live]');
  const mx=[{l:'Temperature',v:fT(c.temp)},{l:'Feels Like',v:fT(c.feels)},{l:'Humidity',v:c.humidity+'%'},
    {l:'Wind',v:c.wind.toFixed(1)+' km/h'},{l:'Gust',v:c.gust.toFixed(1)+' km/h'},{l:'Pressure',v:c.pressure.toFixed(0)+' hPa'},
    {l:'UV Index',v:c.uv.toFixed(1)},{l:'Visibility',v:c.vis.toFixed(1)+' km'},{l:'Precip',v:c.precip.toFixed(2)+' mm'},
    {l:'Heat Index',v:fT(c.heat_index)},{l:'Comfort',v:c.comfort.toFixed(0)+'/100'},{l:'Zone',v:c.zone}];
  document.getElementById('dpm').innerHTML=mx.map(m=>`<div class="dm"><div class="dv">${m.v}</div><div class="dl">${m.l}</div></div>`).join('');
  const fc=FC.filter(f=>f.city===name);
  document.getElementById('dpf').innerHTML=fc.map((f,i)=>`<div class="gl fcard"><div class="fn">${i===0?'Today':f.day.slice(0,3)}</div><div class="fi">${WI[f.wc]||'?'}</div><div class="fth">${fT(f.max)}</div><div class="ftl">${fT(f.min)}</div><div class="ftp">${f.precip_prob>0?f.precip_prob+'%':''}</div></div>`).join('');
  if(dpCh)dpCh.destroy();
  dpCh=new Chart(document.getElementById('dpch'),{type:'line',data:{
    labels:fc.map((f,i)=>i===0?'Today':f.day.slice(0,3)),
    datasets:[
      {label:'Max',data:fc.map(f=>iC?f.max:parseFloat(toF(f.max))),borderColor:'#fbbf24',backgroundColor:'rgba(251,191,36,.07)',fill:true,tension:0.4,borderWidth:2,pointRadius:3,pointBackgroundColor:'#fbbf24'},
      {label:'Min',data:fc.map(f=>iC?f.min:parseFloat(toF(f.min))),borderColor:'#60d0ff',backgroundColor:'rgba(96,208,255,.04)',fill:true,tension:0.4,borderWidth:2,pointRadius:3,pointBackgroundColor:'#60d0ff'},
      {label:'Precip%',data:fc.map(f=>f.precip_prob),borderColor:'rgba(96,208,255,.4)',fill:false,tension:0.4,borderWidth:1.5,borderDash:[4,4],pointRadius:0,yAxisID:'y2'}]},
    options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{labels:{color:'rgba(255,255,255,.45)',font:{size:10},boxWidth:10}},tooltip:TP},
      scales:{x:{grid:G,ticks:TK},y:{grid:G,ticks:{...TK,callback:v=>v+'°'}},y2:{position:'right',grid:{display:false},ticks:{color:'rgba(96,208,255,.4)',font:{size:9},callback:v=>v+'%'},min:0,max:100}}}});
}
function cd(){document.getElementById('dpanel').classList.remove('show');}

function rHist(){
  const h=GS.temp_histogram;
  const lbl=h.edges.slice(0,-1).map((e,i)=>e.toFixed(0)+' to '+h.edges[i+1].toFixed(0)+'C');
  const col=h.edges.slice(0,-1).map(e=>e>30?'rgba(249,115,22,.8)':e>15?'rgba(251,191,36,.8)':e>0?'rgba(96,208,255,.8)':'rgba(147,197,253,.8)');
  new Chart(document.getElementById('hc'),{type:'bar',data:{labels:lbl,datasets:[{label:'Cities',data:h.counts,backgroundColor:col,borderRadius:5}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false},tooltip:TP},scales:{x:{grid:G,ticks:{...TK,maxRotation:45}},y:{grid:G,ticks:{...TK,callback:v=>v+' cities'}}}}});
}
function rZone(){
  const zs=RG.filter(r=>r.cities>0);
  const CO={Tropical:'rgba(249,115,22,.8)',Subtropical:'rgba(251,191,36,.8)',Temperate:'rgba(96,208,255,.8)',Subarctic:'rgba(147,197,253,.8)'};
  new Chart(document.getElementById('zc'),{type:'radar',data:{labels:['Temp','Humidity','Wind','UV','Comfort'],
    datasets:zs.map(z=>({label:z.zone+'('+z.cities+')',
      data:[((z.avg_temp+10)/50*100).toFixed(0),z.avg_humidity,(z.avg_wind/30*100).toFixed(0),(z.avg_uv/12*100).toFixed(0),z.avg_comfort],
      borderColor:CO[z.zone]||'rgba(255,255,255,.5)',backgroundColor:(CO[z.zone]||'rgba(255,255,255,.5)').replace('.8','.12'),borderWidth:2,pointRadius:3}))},
    options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{labels:{color:'rgba(255,255,255,.4)',font:{size:10},boxWidth:10}},tooltip:TP},
      scales:{r:{grid:{color:'rgba(255,255,255,.08)'},angleLines:{color:'rgba(255,255,255,.08)'},pointLabels:{color:'rgba(255,255,255,.5)',font:{size:10}},ticks:{display:false},suggestedMin:0,suggestedMax:100}}}});
}
function rScat(){
  new Chart(document.getElementById('sc'),{type:'scatter',data:{datasets:[{label:'Cities',
    data:CI.map(c=>({x:c.temp,y:c.humidity,name:c.name})),
    backgroundColor:CI.map(c=>c.temp>30?'rgba(249,115,22,.7)':c.temp>15?'rgba(251,191,36,.7)':c.temp>0?'rgba(96,208,255,.7)':'rgba(147,197,253,.7)'),
    borderColor:'transparent',pointRadius:5,pointHoverRadius:8}]},
    options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false},tooltip:{...TP,callbacks:{label:c=>c.raw.name+' '+c.raw.x.toFixed(1)+'C '+c.raw.y+'%'}}},
      scales:{x:{grid:G,ticks:{...TK,callback:v=>v+'C'},title:{display:true,text:'Temperature (C)',color:'rgba(255,255,255,.3)',font:{size:10}}},
              y:{grid:G,ticks:{...TK,callback:v=>v+'%'},title:{display:true,text:'Humidity (%)',color:'rgba(255,255,255,.3)',font:{size:10}}}}}});
}
function rWind(){
  const bins=[0,5,10,15,20,30,40,60,100];
  const ws=CI.map(c=>c.wind);
  const cnt=bins.slice(0,-1).map((_,i)=>ws.filter(w=>w>=bins[i]&&w<bins[i+1]).length);
  new Chart(document.getElementById('wc'),{type:'bar',data:{labels:bins.slice(0,-1).map((b,i)=>b+'-'+bins[i+1]),datasets:[{label:'Cities',data:cnt,backgroundColor:'rgba(96,208,255,.7)',borderRadius:5}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false},tooltip:TP},scales:{x:{grid:G,ticks:TK},y:{grid:G,ticks:TK}}}});
}
function rTrend(){
  const s=[...TR].sort((a,b)=>b.slope-a.slope).slice(0,15);
  new Chart(document.getElementById('tc'),{type:'bar',data:{labels:s.map(t=>t.city),datasets:[{label:'C/day',data:s.map(t=>t.slope),backgroundColor:s.map(t=>t.slope>0?'rgba(249,115,22,.7)':'rgba(147,197,253,.7)'),borderRadius:5}]},options:{responsive:true,maintainAspectRatio:false,indexAxis:'y',plugins:{legend:{display:false},tooltip:TP},scales:{x:{grid:G,ticks:{...TK,callback:v=>v+'C/d'}},y:{grid:{display:false},ticks:{color:'rgba(255,255,255,.5)',font:{size:9}}}}}});
}
function rRank(id,data,key,lbl,col,asc){
  const s=[...data].sort((a,b)=>asc?(a[key]-b[key]):(b[key]-a[key])).slice(0,10);
  new Chart(document.getElementById(id),{type:'bar',data:{labels:s.map(c=>c.name),datasets:[{label:lbl,data:s.map(c=>c[key]),backgroundColor:col,borderRadius:5}]},options:{responsive:true,maintainAspectRatio:false,indexAxis:'y',plugins:{legend:{display:false},tooltip:TP},scales:{x:{grid:G,ticks:TK},y:{grid:{display:false},ticks:{color:'rgba(255,255,255,.5)',font:{size:10}}}}}});
}
function rReg(){
  const ic={Tropical:'Tropical',Subtropical:'Subtropical',Temperate:'Temperate',Subarctic:'Subarctic',Polar:'Polar'};
  document.getElementById('rg').innerHTML=RG.map(r=>`
    <div class="gl rc"><div class="rn">${r.zone} (${r.cities} cities)</div>
    <div class="rr">Avg Temp <span>${r.avg_temp.toFixed(1)}C</span></div>
    <div class="rr">Humidity <span>${r.avg_humidity.toFixed(0)}%</span></div>
    <div class="rr">Avg Wind <span>${r.avg_wind.toFixed(1)} km/h</span></div>
    <div class="rr">Avg UV <span>${r.avg_uv.toFixed(1)}</span></div>
    <div class="rr">Max Temp <span style="color:var(--hot)">${r.max_temp.toFixed(1)}C</span></div>
    <div class="rr">Min Temp <span style="color:var(--cold)">${r.min_temp.toFixed(1)}C</span></div>
    <div class="rr">Comfort <span style="color:var(--green)">${r.avg_comfort.toFixed(0)}/100</span></div></div>`).join('');
}
rSt();rTbl();rHist();rZone();rScat();rWind();rTrend();rReg();
rRank('hot',CI,'temp','Temp C','rgba(249,115,22,.75)',false);
rRank('cold',CI,'temp','Temp C','rgba(147,197,253,.75)',true);
rRank('wnd',CI,'wind','Wind km/h','rgba(96,208,255,.75)',false);
rRank('cft',CI,'comfort','Score','rgba(52,211,153,.75)',false);
"""
    + '</sc'+'ript></body></html>'
    )

    with open(os.path.join(OUT, "aethercast_dashboard.html"), "w", encoding="utf-8") as f:
        f.write(html)

    print("\n" + "="*60)
    print("  ALL FILES SAVED TO:")
    print("  " + OUT)
    print("="*60)
    print("  current_weather.csv")
    print("  forecast_7day.csv")
    print("  trend_analysis.csv")
    print("  regional_stats.csv")
    print("  global_stats.json")
    print("  aethercast_dashboard.html  <-- open in browser!")
    print("="*60)
    print("\n  DONE! Double-click aethercast_dashboard.html to view.\n")

if __name__ == "__main__":
    run()