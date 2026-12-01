# AI use: This file was created by Jenzzo Joyosa. Cladue was used to assist in code optimizatio and comments.

# Features and next-day labels for issue #6.
#
# Reads the NASA POWER CSV, builds the 14 features we agreed on for each day,
# and labels each day with tomorrow's rain: 1 if PRECTOTCORR >= 5 mm, else 0.
#
# load_features() returns:
#   X              (N, 14) array of raw, unscaled features
#   y              (N,) array of next-day labels, 0 or 1
#   dates          list of 'YYYY-MM-DD' strings, one per sample
#   feature_names  the 14 column names, in order
#
# Run from the project root to print the shape, the label balance and the
# first row:
#     python src/features.py

import csv
import math
import numpy as np

DATA_PATH = "data/nasa_power_los_banos_2001_2025.csv"
RAIN_THRESHOLD_MM = 5.0          # tomorrow counts as rainy at 5 mm or more

# The 14 features. Every script uses them in this order.
FEATURE_NAMES = [
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "QV2M",
    "PS",
    "WS10M",
    "CLOUD_AMT",
    "ALLSKY_SFC_SW_DWN",
    "PRECTOTCORR",          # today's rain
    "WD10M_sin",            # wind direction as a point on a circle
    "WD10M_cos",
    "DOY_sin",              # day of the year as a point on a circle
    "DOY_cos",
]

# The columns we read from the CSV.
_RAW_COLS = [
    "T2M", "T2M_MAX", "T2M_MIN",
    "RH2M", "QV2M", "PS",
    "WS10M",
    "CLOUD_AMT",
    "ALLSKY_SFC_SW_DWN",
    "PRECTOTCORR",
    "WD10M",    # only used to make the sin and cos columns
]


def _is_leap(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def _day_of_year(year: int, month: int, day: int) -> int:
    # January 1 is day 1.
    days_in_month = [31, 28 + _is_leap(year), 31, 30, 31, 30,
                     31, 31, 30, 31, 30, 31]
    return sum(days_in_month[:month - 1]) + day


def _doy_fraction(year: int, month: int, day: int) -> float:
    # How far into the year the day is, from just above 0 up to 1.
    doy = _day_of_year(year, month, day)
    total = 366 if _is_leap(year) else 365
    return doy / total


def load_features(path: str = DATA_PATH):
    # Reads the CSV at path (relative to the project root) and returns
    # (X, y, dates, feature_names). The file starts with a NASA header of
    # varying length. The real column names are on the first line that starts
    # with 'YEAR', and every line after that is one day.
    rows = []     # one dict of column -> value per day
    dates_raw = []

    with open(path, newline="", encoding="utf-8") as fh:
        # Skip the NASA header until we reach the column names.
        header = None
        for raw_line in fh:
            stripped = raw_line.strip()
            if stripped.startswith("YEAR"):
                header = [c.strip() for c in stripped.split(",")]
                break

        if header is None:
            raise ValueError(
                "Could not find the data header row (expected a line "
                "starting with 'YEAR') in " + path
            )

        reader = csv.DictReader(fh, fieldnames=header)
        for row in reader:
            stripped_row = {k.strip(): v.strip() for k, v in row.items()}
            yr  = int(stripped_row["YEAR"])
            mo  = int(stripped_row["MO"])
            dy  = int(stripped_row["DY"])
            date_str = f"{yr:04d}-{mo:02d}-{dy:02d}"
            dates_raw.append((date_str, yr, mo, dy))

            rec = {}
            for col in _RAW_COLS:
                rec[col] = float(stripped_row[col])
            rows.append(rec)

    # The last day has no tomorrow to label it with, so it is not a sample.
    n_total = len(rows)
    N = n_total - 1

    X = np.zeros((N, len(FEATURE_NAMES)), dtype=np.float64)
    y = np.zeros(N, dtype=np.int32)
    dates_out = []

    for i in range(N):
        r = rows[i]
        _, yr, mo, dy = dates_raw[i]

        # Wind direction in radians for sin and cos, which put 359 and 1
        # degrees close together.
        wd_rad = math.radians(r["WD10M"])

        # Same idea for the calendar, so Dec 31 and Jan 1 end up close together.
        doy_frac = _doy_fraction(yr, mo, dy)
        doy_angle = 2.0 * math.pi * doy_frac

        X[i] = [
            r["T2M"],
            r["T2M_MAX"],
            r["T2M_MIN"],
            r["RH2M"],
            r["QV2M"],
            r["PS"],
            r["WS10M"],
            r["CLOUD_AMT"],
            r["ALLSKY_SFC_SW_DWN"],
            r["PRECTOTCORR"],
            math.sin(wd_rad),          # WD10M_sin
            math.cos(wd_rad),          # WD10M_cos
            math.sin(doy_angle),       # DOY_sin
            math.cos(doy_angle),       # DOY_cos
        ]

        # The label comes from tomorrow's rain.
        next_precip = rows[i + 1]["PRECTOTCORR"]
        y[i] = 1 if next_precip >= RAIN_THRESHOLD_MM else 0

        dates_out.append(dates_raw[i][0])

    return X, y, dates_out, FEATURE_NAMES


# Quick check when this file is run on its own.
if __name__ == "__main__":
    X, y, dates, feat_names = load_features()

    print(f"Loaded {len(dates)} samples with {X.shape[1]} features.")
    print(f"Date range : {dates[0]}  to  {dates[-1]}")
    print()

    n_rain = int(y.sum())
    n_dry  = len(y) - n_rain
    print(f"Label balance:")
    print(f"  Rainy (>=5 mm next day) : {n_rain}  ({100*n_rain/len(y):.1f}%)")
    print(f"  Dry   (<5 mm next day)  : {n_dry}   ({100*n_dry/len(y):.1f}%)")
    print()

    print("Features (first sample, " + dates[0] + "):")
    for name, val in zip(feat_names, X[0]):
        print(f"  {name:25s}: {val:10.4f}")
    print()
    print(f"First label (will it rain on {dates[1]}?): {y[0]}")
