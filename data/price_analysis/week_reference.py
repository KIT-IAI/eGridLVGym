"""Reference values for the assignment of the joint price file to the weeks of the simulator (internal).

Usage (from anywhere):
    python data/price_analysis/week_reference.py

Proposed assignment (30 Nov 2026): the price of time step t of price year y is the row
    offset(y) + t      of data/spotmarket_reduced_quarters_2023_2024_2025.csv,
where t is the time step of the simulator as today (start day * 96 + step within the week) and offset(y) is the row
of 1 January of year y (0, 35040 and 70176). Every year is therefore indexed by its own day of the year, exactly as
the 2023 file is indexed today; 29 February 2024 is not removed and no day is inserted. The simulator uses the days
3 to 359 of a year only, so that the index never leaves the year.

Writes week_reference.csv next to this script: one row per price year and week with the split, the first row, the
time stamp of that row, the first clipped price and the sum of the clipped price over the 672 steps of the week. A
changed simulator can be tested against it: for every price year and week, the prices it returns must reproduce
these values, and for 2023 they must equal the prices of the present simulator.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
YEARS = [2023, 2024, 2025]
WEEK_START_DAYS = list(range(3, 356, 7))


def split_of(week):
    return "test" if week % 5 == 4 else "validation" if week % 5 == 2 else "training"


def main():
    joint = pd.read_csv(DATA / "spotmarket_reduced_quarters_2023_2024_2025.csv", index_col=0, parse_dates=True)
    old = pd.read_csv(DATA / "spotmarket_reduced_quarters_2023.csv", index_col=0, parse_dates=True)
    rows = []
    for year in YEARS:
        offset = int((joint.index < pd.Timestamp(year, 1, 1)).sum())
        assert joint.index[offset] == pd.Timestamp(year, 1, 1), year
        for week, day in enumerate(WEEK_START_DAYS):
            first = offset + day * 96
            part = joint.iloc[first: first + 672]
            assert len(part) == 672 and part.index[-1].year == year, (year, week)
            rows.append({"price_year": year, "week": week, "split": split_of(week), "start_day": day,
                         "first_row": first, "first_timestamp": joint.index[first],
                         "first_price_clipped": round(float(part.price_clipped.iloc[0]), 6),
                         "sum_price_clipped": round(float(part.price_clipped.sum()), 6),
                         "sum_price": round(float(part.price.sum()), 6)})
            if year == 2023:   # the uncapped price of 2023 must be the price of the present file at the same step
                assert (old.price.iloc[day * 96: day * 96 + 672].to_numpy() == part.price.to_numpy()).all(), week
    ref = pd.DataFrame(rows)
    ref.to_csv(HERE / "week_reference.csv", index=False)
    print(ref.groupby(["price_year", "split"]).size().unstack().to_string())
    print("offsets:", {y: int((joint.index < pd.Timestamp(y, 1, 1)).sum()) for y in YEARS})
    print(ref[ref.week == 8][["price_year", "week", "split", "first_row", "first_timestamp"]].to_string(index=False))


if __name__ == "__main__":
    main()
