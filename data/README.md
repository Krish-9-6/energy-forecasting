# Data

Raw data is not committed. Download each file manually into `data/raw/`.
`data/raw/` and `data/processed/` are git-ignored.

Check each license on the source page before publishing anything derived from it.

| Role | Source | Download | License |
|---|---|---|---|
| Main: Delhi hourly load + weather, 2018-01-01 to 2025-03-25 | IEEE DataPort, "Multi-Year Hourly Electricity Demand and Weather Dataset for Probabilistic Load Forecasting and Energy Management in Delhi India" | Search the title on ieee-dataport.org (free login may be needed). Save to `data/raw/` | Check dataset page |
| National: India demand, solar, wind, hourly, Sep 2021 to Jun 2025 | Mendeley Data (Grid-India data) | https://doi.org/10.17632/y58jknpgs8.2 | Check dataset page |
| Operator forecast baseline (load + ENTSO-E day-ahead forecast) | Open Power System Data, time series | https://data.open-power-system-data.org/time_series | Check package page |
| Extra weather (optional) | Open-Meteo historical API | archive-api.open-meteo.com | CC BY 4.0, non-commercial free tier |
| Paper comparison (optional) | PJM hourly energy consumption | Check source | Check source |

Fill the License column with the exact license once each file is downloaded.
