# AetherCast 🌍

**A global weather analytics engine that pulls live data for 50 cities worldwide, runs statistical analysis on it, and renders the results in a polished interactive dashboard.**

AetherCast fetches real-time and 7-day forecast data from the free [Open-Meteo](https://open-meteo.com/) API for 50 major cities across every continent, computes derived metrics (heat index, wind chill, comfort score, anomaly detection, warming/cooling trends), and generates a self-contained HTML dashboard with interactive charts — no server, no database, no API key required.

---

## ✨ Features

- **50-city global coverage** — from Reykjavík to Singapore to Buenos Aires
- **Live data with automatic fallback** — pulls from Open-Meteo's free API; if the request fails or `requests` isn't installed, falls back to a seeded weather simulator so the pipeline never breaks
- **Statistical analysis with NumPy & SciPy**
  - Global temperature distribution (mean, median, std, skew, percentiles)
  - Temperature ↔ humidity correlation
  - Z-score based anomaly detection (extreme heat / extreme cold flags)
  - 7-day linear regression trend per city (warming / cooling / stable)
- **Derived comfort metrics** — heat index, wind chill, and a custom 0–100 comfort score
- **Climate zone classification** — Tropical, Subtropical, Temperate, Subarctic, Polar
- **Interactive HTML dashboard** — built with [Chart.js](https://www.chartjs.org/), includes:
  - Sortable city table with live search/filter
  - Per-city detail panel with 7-day forecast chart
  - Global temperature histogram, humidity/temp scatter plot, wind distribution
  - Regional climate-zone radar chart
  - Top 10 hottest / coldest / windiest / most comfortable city rankings
  - Warming/cooling trend leaderboard

---

## 📸 Preview

A pre-generated example is included at [`sample_dashboard.html`](sample_dashboard.html) — download it and open in any browser for an instant preview, no setup required.

Running the engine yourself (see below) regenerates this dashboard with fresh data in `output/aethercast_dashboard.html`.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+

### Installation

```bash
git clone https://github.com/T-Santhoshini2007-TECH/aethercast.git
cd aethercast
pip install -r requirements.txt
```

### Run it

```bash
python weather_engine.py
```

All output files are written to an `output/` folder next to the script:

```
output/
├── aethercast_dashboard.html   ← open this in your browser
├── current_weather.csv
├── forecast_7day.csv
├── trend_analysis.csv
├── regional_stats.csv
├── global_stats.json
├── top_hottest.csv
├── top_coldest.csv
├── top_windy.csv
└── top_comfort.csv
```

> **Note:** If you don't have an internet connection or `requests` isn't installed, AetherCast automatically falls back to a deterministic simulated dataset so you can still see the full pipeline and dashboard in action.

---

## 🛠️ Tech Stack

| Purpose | Library |
|---|---|
| Data wrangling | [pandas](https://pandas.pydata.org/) |
| Numerical analysis | [NumPy](https://numpy.org/) |
| Statistics (regression, z-scores) | [SciPy](https://scipy.org/) |
| Live weather data | [Open-Meteo API](https://open-meteo.com/) (free, no key needed) |
| Dashboard charts | [Chart.js](https://www.chartjs.org/) (via CDN) |

---

## 📁 Project Structure

```
aethercast/
├── weather_engine.py     # Main pipeline: fetch → analyze → render
├── requirements.txt
├── LICENSE
├── .gitignore
├── README.md
└── output/               # Generated on each run (git-ignored)
```

---

## 🗺️ Cities Covered

50 cities spanning every inhabited continent, including Chennai, Mumbai, Tokyo, Dubai, London, New York, São Paulo, Cairo, Sydney, and Reykjavík — see `CITIES` in `weather_engine.py` for the full list and coordinates.

---

## 📄 License

This project is licensed under the [Apache License 2.0](LICENSE).

---

## 🙋 Author

**Santhoshini T** — [@T-Santhoshini2007-TECH](https://github.com/T-Santhoshini2007-TECH)
