# AI use: This file was created by Jenzzo Joyosa. Claude was used to assist in code optimization and comments.

# Time split and scaling for issue #7.
#
# The days are split by calendar year, never at random, because rain on one
# day is tied to rain on the next. The scaler is fitted on the training years
# only and then applied to all three parts, so nothing leaks from later years.
#
#   Train        2001-01-01 to 2017-12-31   6,209 samples
#   Validation   2018-01-01 to 2021-12-31   1,461 samples
#   Test         2022-01-01 to 2025-12-30   1,460 samples
#
# The test part ends on 2025-12-30 because each sample is labelled with the
# next day's rain, and 2025-12-31 has no next day in the data.
#
# Running this file saves the arrays to data/processed/:
#   X_train.npy, X_val.npy, X_test.npy   scaled features
#   y_train.npy, y_val.npy, y_test.npy   0/1 labels
#   scaler.npy                           shape (2, 14): the min row and the range row
#
# Run from the project root:
#     python src/split_scale.py           prints the split sizes
#     python src/split_scale.py --check   also checks that no year is in two parts

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import load_features

# Last year of each part. The test part is everything after VAL_END_YEAR.
TRAIN_END_YEAR = 2017
VAL_END_YEAR   = 2021

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "data", "processed")


def fit_scaler(X_train: np.ndarray):
    # Min-max scaler from the training rows. Returns a (2, n_features) array:
    # row 0 is each feature's minimum and row 1 its range. A range of 0 would
    # mean a constant feature, so it becomes 1 to avoid dividing by zero.
    feat_min   = X_train.min(axis=0)
    feat_range = X_train.max(axis=0) - feat_min
    feat_range = np.where(feat_range == 0, 1.0, feat_range)
    return np.stack([feat_min, feat_range], axis=0)


def apply_scaler(X: np.ndarray, scaler: np.ndarray) -> np.ndarray:
    # (X - row 0) / row 1. With fit_scaler that is min-max scaling, where the
    # training data lands in [0, 1] and later years can go a bit outside it.
    # With fit_zscore the same formula gives z-scores.
    feat_min, feat_range = scaler[0], scaler[1]
    return (X - feat_min) / feat_range


def fit_zscore(X_train: np.ndarray):
    # Z-score scaler from the training rows, added for KNN in issue #11.
    # Returns a (2, n_features) array: row 0 is each feature's mean and row 1
    # its standard deviation (0 becomes 1, same reason as above).
    #
    # KNN measures distances, so every feature should count about the same.
    # Min-max squeezes a feature by its two most extreme days, while z-scores
    # use the spread of all the training days. That suited KNN better
    # (validation F1 0.672 instead of 0.626 at k=61).
    feat_mean = X_train.mean(axis=0)
    feat_std  = X_train.std(axis=0)
    feat_std  = np.where(feat_std == 0, 1.0, feat_std)
    return np.stack([feat_mean, feat_std], axis=0)


def make_splits(save: bool = True, scaling: str = "minmax"):
    # Loads the features, splits them by year, scales them and returns a dict
    # with X_, y_ and dates_ for train, val and test, plus the scaler and the
    # feature names. scaling is "minmax" (the default) or "zscore". Either way
    # the scaler only sees the training years. save=True also writes the
    # arrays to data/processed/.
    X, y, dates, feature_names = load_features()

    # The dates look like 'YYYY-MM-DD', so the year is the first 4 characters.
    years = np.array([int(d[:4]) for d in dates])

    train_mask = years <= TRAIN_END_YEAR
    val_mask   = (years > TRAIN_END_YEAR) & (years <= VAL_END_YEAR)
    test_mask  = years > VAL_END_YEAR

    X_train, y_train = X[train_mask], y[train_mask]
    X_val,   y_val   = X[val_mask],   y[val_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]

    dates_train = [d for d, m in zip(dates, train_mask) if m]
    dates_val   = [d for d, m in zip(dates, val_mask)   if m]
    dates_test  = [d for d, m in zip(dates, test_mask)  if m]

    # Fit the scaler on the training years only.
    if scaling == "minmax":
        scaler = fit_scaler(X_train)
    elif scaling == "zscore":
        scaler = fit_zscore(X_train)
    else:
        raise ValueError('scaling must be "minmax" or "zscore"')

    X_train_sc = apply_scaler(X_train, scaler)
    X_val_sc   = apply_scaler(X_val,   scaler)
    X_test_sc  = apply_scaler(X_test,  scaler)

    if save:
        os.makedirs(OUT_DIR, exist_ok=True)
        np.save(os.path.join(OUT_DIR, "X_train.npy"), X_train_sc)
        np.save(os.path.join(OUT_DIR, "X_val.npy"),   X_val_sc)
        np.save(os.path.join(OUT_DIR, "X_test.npy"),  X_test_sc)
        np.save(os.path.join(OUT_DIR, "y_train.npy"), y_train)
        np.save(os.path.join(OUT_DIR, "y_val.npy"),   y_val)
        np.save(os.path.join(OUT_DIR, "y_test.npy"),  y_test)
        np.save(os.path.join(OUT_DIR, "scaler.npy"),  scaler)

    return {
        "X_train": X_train_sc, "X_val": X_val_sc, "X_test": X_test_sc,
        "y_train": y_train,    "y_val": y_val,     "y_test": y_test,
        "dates_train": dates_train,
        "dates_val":   dates_val,
        "dates_test":  dates_test,
        "scaler":      scaler,
        "feature_names": feature_names,
    }


if __name__ == "__main__":
    check_mode = "--check" in sys.argv

    splits = make_splits(save=True)

    def _stats(name, X, y):
        n1 = int(y.sum())
        pct = 100.0 * n1 / len(y) if len(y) else 0.0
        print(f"  {name:10s}: {len(y):6d} samples  |  "
              f"rainy={n1} ({pct:.1f}%)  "
              f"X in [{X.min():.3f}, {X.max():.3f}]")

    print("Split sizes and label balance:")
    _stats("train",      splits["X_train"], splits["y_train"])
    _stats("validation", splits["X_val"],   splits["y_val"])
    _stats("test",       splits["X_test"],  splits["y_test"])
    print()

    # First and last date of each part.
    print("Date boundaries:")
    for key in ("train", "val", "test"):
        d = splits[f"dates_{key}"]
        print(f"  {key:10s}: {d[0]}  to  {d[-1]}")
    print()

    # The min and range the scaler learned, for the first 5 features.
    sc = splits["scaler"]
    print("Scaler (min, range) for first 5 features:")
    for i, name in enumerate(splits["feature_names"][:5]):
        print(f"  {name:25s}  min={sc[0,i]:9.3f}  range={sc[1,i]:9.3f}")
    print()

    if check_mode:
        # No year should show up in more than one part.
        train_yrs = {int(d[:4]) for d in splits["dates_train"]}
        val_yrs   = {int(d[:4]) for d in splits["dates_val"]}
        test_yrs  = {int(d[:4]) for d in splits["dates_test"]}
        overlap_tv = train_yrs & val_yrs
        overlap_vt = val_yrs & test_yrs
        overlap_tt = train_yrs & test_yrs
        ok = not (overlap_tv or overlap_vt or overlap_tt)
        print(f"Leakage check: {'PASS' if ok else 'FAIL'}")
        if not ok:
            print(f"  train & val  : {overlap_tv}")
            print(f"  val & test   : {overlap_vt}")
            print(f"  train & test : {overlap_tt}")

    print(f"Arrays saved to {os.path.abspath(OUT_DIR)}/")
