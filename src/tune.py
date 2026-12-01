# Tuning on the validation years for issue #26.
#
# Each method is trained on 2001-2017 and scored on 2018-2021 once for every
# setting in its grid. The setting with the best F1 on rainy days wins. If two
# settings tie, the one with higher recall wins, then the one with higher
# accuracy. make_splits also hands back the test years, but this script never
# touches them.
#
# The scalers and the Naive Bayes bin edges come from the training years only.
#
# Run from the project root: python src/tune.py

import csv
import json
import os
import sys
import time
from itertools import product

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_scale import make_splits
from knn import KNNClassifier
from naive_bayes import NaiveBayesClassifier
from perceptron import AveragedPerceptron
from metrics import all_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
TUNE_DIR = os.path.join(RESULTS, "tuning")

# The settings we try. We kept the grids small on purpose: 48 runs in total.
KNN_GRID = list(product([21, 41, 61, 81], [1.0, 2.0, 3.0]))                   # (k, p)
NB_GRID = list(product([5, 8, 10, 12], [0.1, 0.5, 1.0, 2.0]))                 # (bins, smoothing)
PERCEPTRON_GRID = list(product([5, 10, 20, 30, 50], [0.01, 0.05, 0.1, 0.5]))  # (epochs, lr)
SEED = 42

# The keys of a result row that are settings and not scores.
SETTING_KEYS = ("k", "p", "bins", "smoothing", "epochs", "learning_rate", "seed", "scaling")


def evaluate(y, pred, method, settings, elapsed):
    # One row of the tuning table: the method, its settings, its scores and
    # how long the run took.
    m = all_metrics(y, pred)
    row = {"method": method, **settings,
           "accuracy": m["accuracy"], "precision": m["precision"],
           "recall": m["recall"], "f1": m["f1"],
           "TP": m["TP"], "FP": m["FP"], "FN": m["FN"], "TN": m["TN"],
           "run_time_seconds": elapsed}
    return row


def choose_best(rows):
    # Highest F1 first, then recall, then accuracy.
    return max(rows, key=lambda r: (r["f1"], r["recall"], r["accuracy"]))


def pick_settings(row):
    # Only the settings part of a row, for the summary table.
    return {k: v for k, v in row.items() if k in SETTING_KEYS}


def save_csv(path, rows):
    # The columns are every key we see, in the order they first show up.
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    os.makedirs(TUNE_DIR, exist_ok=True)

    # Min-max features for Naive Bayes, z-scores for KNN and the Perceptron.
    # We only use the train and validation parts of these.
    mm = make_splits(save=False, scaling="minmax")
    zs = make_splits(save=False, scaling="zscore")
    y_val = mm["y_val"]

    all_rows = []
    best_by_method = {}

    # KNN: number of neighbors k and the Minkowski exponent p.
    rows = []
    for k, p in KNN_GRID:
        start = time.perf_counter()
        model = KNNClassifier(k=k, p=p).fit(zs["X_train"], zs["y_train"])
        pred = model.predict(zs["X_val"])
        elapsed = time.perf_counter() - start
        settings = {"k": k, "p": p, "scaling": "zscore"}
        rows.append(evaluate(y_val, pred, "knn", settings, elapsed))
    best_by_method["knn"] = choose_best(rows)
    all_rows += rows
    save_csv(os.path.join(TUNE_DIR, "knn_tuning.csv"), rows)

    # Naive Bayes: number of bins and the Laplace smoothing value.
    rows = []
    for bins, smoothing in NB_GRID:
        start = time.perf_counter()
        model = NaiveBayesClassifier(bins=bins, smoothing=smoothing).fit(mm["X_train"], mm["y_train"])
        pred = model.predict(mm["X_val"])
        elapsed = time.perf_counter() - start
        settings = {"bins": bins, "smoothing": smoothing, "scaling": "minmax"}
        rows.append(evaluate(y_val, pred, "naive_bayes", settings, elapsed))
    best_by_method["naive_bayes"] = choose_best(rows)
    all_rows += rows
    save_csv(os.path.join(TUNE_DIR, "naive_bayes_tuning.csv"), rows)

    # Perceptron: epochs and learning rate. The seed stays fixed so the
    # shuffling is the same in every run.
    rows = []
    for epochs, lr in PERCEPTRON_GRID:
        start = time.perf_counter()
        model = AveragedPerceptron(n_epochs=epochs, seed=SEED, lr=lr).fit(zs["X_train"], zs["y_train"])
        pred = model.predict(zs["X_val"])
        elapsed = time.perf_counter() - start
        settings = {"epochs": epochs, "learning_rate": lr, "seed": SEED, "scaling": "zscore"}
        rows.append(evaluate(y_val, pred, "perceptron", settings, elapsed))
    best_by_method["perceptron"] = choose_best(rows)
    all_rows += rows
    save_csv(os.path.join(TUNE_DIR, "perceptron_tuning.csv"), rows)

    # Save all 48 rows together, then the winners as JSON and as a table.
    save_csv(os.path.join(TUNE_DIR, "all_settings.csv"), all_rows)

    with open(os.path.join(TUNE_DIR, "best_settings.json"), "w", encoding="utf-8") as f:
        json.dump(best_by_method, f, indent=2)
        f.write("\n")

    with open(os.path.join(TUNE_DIR, "best_settings.md"), "w", encoding="utf-8") as f:
        f.write("# Issue #26 — Best validation settings\n\n"
                "Selection criterion: highest validation F1 for rainy class; "
                "ties resolved by recall, then accuracy. Test years were not evaluated.\n\n")
        f.write("| Method | Best settings | Accuracy | Precision | Recall | F1 |\n"
                "|---|---|---:|---:|---:|---:|\n")
        for name, r in best_by_method.items():
            f.write(f"| {name} | `{pick_settings(r)}` | {r['accuracy']:.4f} | "
                    f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |\n")

    print("Best settings by validation F1:")
    for name, r in best_by_method.items():
        print(f"{name}: settings={pick_settings(r)} | F1={r['f1']:.4f} | "
              f"Recall={r['recall']:.4f} | Accuracy={r['accuracy']:.4f}")
    print(f"\nSaved tuning tables and best-settings summary to results/tuning/ "
          f"({len(all_rows)} configurations).")


if __name__ == "__main__":
    main()
