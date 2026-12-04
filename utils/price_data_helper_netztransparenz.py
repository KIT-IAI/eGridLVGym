"""Prepare spot market prices from the exports of netztransparenz.de in the form of
data/spotmarket_reduced_quarters_2023.csv.

Usage (from the repository root):
    python utils/price_data_helper_netztransparenz.py

Inputs (export "Spotmarktpreis nach § 3 Nr. 42a EEG", values in ct/kWh, time zone stated per row: CET, CEST or UTC):
    data/spotmarket_01012023_30092025.csv       hourly values from 1 January 2023 to 30 September 2025
    data/spotmarket_01102025_31102026.csv       quarter-hourly values from 1 October 2025 to 31 October 2026
      (the publication is quarter-hourly from 1 October 2025 on and hourly before)
Outputs (15-minute grid, local wall-clock index, columns price, price_clipped, price_clipped_normalized,
price_normalized):
    data/spotmarket_reduced_quarters_2024.csv             calendar year 2024, bounds of its own quarters
    data/spotmarket_reduced_quarters_2025.csv             calendar year 2025, bounds of its own quarters
    data/spotmarket_reduced_quarters_2023_2024_2025.csv   the three calendar years in one file with one pair of bounds
data/spotmarket_reduced_quarters_2023.csv is produced by utils/price_data_helper.py and is not written here; its
column price equals the 2023 part of the joint file.

Every row is brought to UTC with the time zone it states and then converted to local time (Europe/Berlin), so that
the result follows the convention of the 2023 file: local wall-clock index, the repeated hour at the end of daylight
saving time dropped (first value kept), the missing hour at its start filled with the previous value, hourly values
repeated for their four quarters. The quarter-hourly values of October to December 2025 are averaged to hourly values
first, so that the three years have the same resolution.

Clipping and normalization follow clip_and_normalize_price() in utils/price_data_helper.py: bounds
q15 - 1.5 (q85 - q15) and q85 + 1.5 (q85 - q15), normalization by the largest absolute clipped value. The yearly files
take q15 and q85 from all quarters of their year. The joint file takes them from the training weeks of the three years
only (split of the 51 weeks of the simulator into 31 training, 10 validation and 10 test weeks, see TRAIN_WEEKS), so
that the validation and test weeks do not enter the bounds.

The simulator (egridlv_gym/envs/base_gym.py) still reads the 2023 file; this script does not change that.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCES = ["spotmarket_01012023_30092025.csv", "spotmarket_01102025_31102026.csv"]
UTC_OFFSET_HOURS = {"UTC": 0, "CET": 1, "CEST": 2}   # the export states the time zone of every row
YEARLY = [2024, 2025]                                # 2023 is produced by utils/price_data_helper.py
JOINT = [2023, 2024, 2025]
BOUND_YEARS = [2023, 2024, 2025]                     # years whose training weeks define the bounds of the joint file

# weeks of the simulator: start days 3, 10, ..., 353 of the year (base_gym.py), 672 quarters each.
# Split proposed on 30 Nov 2026: test = every fifth week (index 4, 9, ...), validation = index 2, 7, ..., rest training.
WEEK_START_DAYS = list(range(3, 356, 7))
TEST_WEEKS = [i for i in range(len(WEEK_START_DAYS)) if i % 5 == 4]
VAL_WEEKS = [i for i in range(len(WEEK_START_DAYS)) if i % 5 == 2]
TRAIN_WEEKS = [i for i in range(len(WEEK_START_DAYS)) if i % 5 not in (2, 4)]


def load_hourly():
    """Hourly prices in local wall-clock time from all exports."""
    parts = []
    for source in SOURCES:
        raw = pd.read_csv(DATA / source, sep=";", encoding="utf-8-sig")
        assert set(raw["Zeitzone von"]) <= set(UTC_OFFSET_HOURS), "unknown time zone in the export"
        stamp = pd.to_datetime(raw["Datum"] + " " + raw["von"], format="%d.%m.%Y %H:%M")
        utc = (stamp - pd.to_timedelta(raw["Zeitzone von"].map(UTC_OFFSET_HOURS), unit="h")).dt.tz_localize("UTC")
        local = utc.dt.tz_convert("Europe/Berlin").dt.tz_localize(None)   # wall-clock time as in the 2023 file
        price = raw["Spotmarktpreis in ct/kWh"].astype(str).str.replace(",", ".").astype(float).to_numpy()
        parts.append(pd.Series(price, index=pd.DatetimeIndex(local.to_numpy())))
    prices = pd.concat(parts).sort_index(kind="stable")
    prices = prices[~prices.index.duplicated(keep="first")]
    return prices.groupby(prices.index.floor("h")).mean()   # quarter-hourly values are averaged to hourly values


def prepare_price_data(hourly, year):
    # the grid is spanned explicitly, so that the last hourly value also fills its last three quarters
    quarters = pd.date_range(f"{year}-01-01 00:00", f"{year}-12-31 23:45", freq="15min")
    assert hourly.index[0] <= quarters[0] and hourly.index[-1] >= quarters[-1] - pd.Timedelta("45min"), "exports do not cover the year"
    return pd.DataFrame({"price": hourly.reindex(quarters, method="pad")})


def price_bounds(price):
    q1 = price.quantile(0.15)
    q3 = price.quantile(0.85)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def clip_and_normalize_price(data, lower_bound, upper_bound):
    data["price_clipped"] = np.clip(data["price"], lower_bound, upper_bound)
    data["price_clipped_normalized"] = data["price_clipped"] / data["price_clipped"].abs().max()
    data["price_normalized"] = data["price"] / data["price"].abs().max()
    return data


def training_quarters(data):
    """Quarters of the training weeks of one calendar year."""
    mask = np.zeros(len(data), dtype=bool)
    for i in TRAIN_WEEKS:
        mask[WEEK_START_DAYS[i] * 96: WEEK_START_DAYS[i] * 96 + 672] = True
    return data[mask]


def report(target, prices, lo, hi):
    with open(DATA / target, "w") as f:
        prices.to_csv(f)
    print(f"{target}: {len(prices)} rows, {prices.index[0]} to {prices.index[-1]}")
    print(f"  price {prices.price.min():.3f} to {prices.price.max():.3f} ct/kWh, mean {prices.price.mean():.3f}")
    print(f"  clipping bounds {lo:.3f} and {hi:.3f} ct/kWh, clipped quarters "
          f"{int((prices.price < lo).sum())} below, {int((prices.price > hi).sum())} above")


if __name__ == "__main__":
    hourly = load_hourly()
    for year in YEARLY:
        prices = prepare_price_data(hourly, year)
        lo, hi = price_bounds(prices["price"])
        report(f"spotmarket_reduced_quarters_{year}.csv", clip_and_normalize_price(prices, lo, hi), lo, hi)

    years = {year: prepare_price_data(hourly, year) for year in JOINT}
    lo, hi = price_bounds(pd.concat([training_quarters(years[year]) for year in BOUND_YEARS])["price"])
    joint = clip_and_normalize_price(pd.concat([years[year] for year in JOINT]), lo, hi)
    report("spotmarket_reduced_quarters_" + "_".join(str(year) for year in JOINT) + ".csv", joint, lo, hi)
    print(f"  bounds from the {len(TRAIN_WEEKS)} training weeks of {' and '.join(str(y) for y in BOUND_YEARS)} "
          f"({len(VAL_WEEKS)} validation and {len(TEST_WEEKS)} test weeks excluded)")
