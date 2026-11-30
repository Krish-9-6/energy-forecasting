# Data

Raw data is not committed. `data/raw/` and `data/processed/` are git-ignored.
All timestamps are IST (Asia/Kolkata, UTC+5:30, no daylight saving). Demand is in MW.

## Sources

| Role | Source | License | File(s) in `data/raw/` |
|---|---|---|---|
| Main: all-India + 5 regional grids, hourly, 2019-01-01 to 2024-04-30 | Kaggle, "Hourly Load India - Electrical Load Forecasting" (Shubham Vashisht), https://www.kaggle.com/datasets/shubhamvashisht/hourly-load-india-electrical-load-forecasting. Uploader cites Grid-India and the RLDCs. | CC BY 4.0 | `hourlyLoadDataIndia.xlsx` |
| Reference + April 2024 correction: all-India demand, solar, wind, hourly, 2024-01-01 to 2025-06-24 | Mendeley Data, Mukherjee, Kalita, Kumar (IIT Guwahati, POWERGRID), data from Grid-India NERLDC, https://doi.org/10.17632/y58jknpgs8.2 | CC BY 4.0 | `Electricity Demand, Solar and Wind Generation Data/January 2024- June 2025.xlsx` |
| Weather: hourly temperature and relative humidity, one city per region | Open-Meteo historical archive, https://open-meteo.com | CC BY 4.0 | `weather_open_meteo.csv` |

The Mendeley folder also holds monthly files (Sep 2021 - Dec 2023). They are raw SCADA
exports at 5-min / 10-s resolution and are not used.

## Download

1. Kaggle: log in (free), download, save `hourlyLoadDataIndia.xlsx` to `data/raw/`.
2. Mendeley: "Download All" on the DOI page, unzip the folder into `data/raw/`.
3. Weather and validation report: `make data` (calls the Open-Meteo API, then writes
   `results/data_validation.json`).

Weather cities: Delhi (north), Mumbai (west), Kolkata (east), Chennai (south), Guwahati
(northeast). National temperature is the average weighted by each region's 2019 demand share.

## Corrections

**Kaggle April 2024 is wrong.** In Jan-Mar 2024 the two sources agree (correlation 0.998,
median difference -0.66%). In April 2024 they diverge, and only Mendeley matches the
official monthly figures:

| April 2024 | Official | Kaggle | Mendeley |
|---|---|---|---|
| Energy (BU) | 144.25-144.89 | 134.23 | 144.28 |
| Peak (GW) | 224.18 | 219.43 | 223.07 |

Official figures: Ministry of Power data as reported by
[Business Standard](https://business-standard.com/industry/news/power-consumption-increases-by-11-to-144-25-billion-units-in-april-124050100480_1.html)
and [Zee Business](https://zeebiz.com/economy-infra/news-india-power-consumption-in-gw-rises-11-to-14489-billion-units-in-april-287568).
Kaggle's April 2023 (130.6 BU) matches the official 130.08 BU, so only April 2024 is affected.
Kaggle and Mendeley values above are in `results/data_validation.json`.

Fix, in `src/data/load.py::correct_bad_month` (raw files are never edited):
- April 2024 national demand: replaced with Mendeley values.
- April 2024 regional demand: set to missing (no reference to correct it against).
- Everything else: Kaggle unchanged.

`tests/test_data.py` checks that the corrected April 2024 energy is within 1% of 144.25 BU
and that the Jan-Mar 2024 overlap correlation stays above 0.99.
