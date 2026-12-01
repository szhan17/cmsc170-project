# AI use: This file was created by Jenzzo Joyosa. Claude was used to assist in code optimization and comments.

# Metrics for issue #9, written from scratch with NumPy only.
#
# Rainy days (label 1, at least 5 mm) are the positive class. Every function
# takes plain Python lists or 1-D NumPy arrays of 0s and 1s.
#
#   confusion_matrix(y_true, y_pred)     gives (TP, FP, FN, TN)
#   accuracy, precision, recall, f1      give one number between 0 and 1
#   all_metrics(y_true, y_pred)          gives all of the above in one dict
#   print_report(y_true, y_pred, label)  prints a small table
#
# Run from the project root to check the math on a small example:
#     python src/metrics.py

import numpy as np
import sys


def confusion_matrix(y_true, y_pred):
    # Counts the four outcomes, with rainy (1) as the positive class:
    # TP = rain predicted and it rained, FP = rain predicted but it was dry,
    # FN = dry predicted but it rained, TN = dry predicted and it was dry.
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int32).ravel()

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true length {len(y_true)} != y_pred length {len(y_pred)}"
        )

    TP = int(np.sum((y_true == 1) & (y_pred == 1)))
    FP = int(np.sum((y_true == 0) & (y_pred == 1)))
    FN = int(np.sum((y_true == 1) & (y_pred == 0)))
    TN = int(np.sum((y_true == 0) & (y_pred == 0)))
    return TP, FP, FN, TN


def accuracy(y_true, y_pred) -> float:
    # Share of days we got right: (TP + TN) / all days.
    TP, FP, FN, TN = confusion_matrix(y_true, y_pred)
    total = TP + FP + FN + TN
    return (TP + TN) / total if total > 0 else 0.0


def precision(y_true, y_pred) -> float:
    # When we said rain, how often did it rain? TP / (TP + FP).
    # 0.0 if we never said rain.
    TP, FP, FN, TN = confusion_matrix(y_true, y_pred)
    denom = TP + FP
    return TP / denom if denom > 0 else 0.0


def recall(y_true, y_pred) -> float:
    # Of the days it rained, how many did we catch? TP / (TP + FN).
    # 0.0 if it never rained.
    TP, FP, FN, TN = confusion_matrix(y_true, y_pred)
    denom = TP + FN
    return TP / denom if denom > 0 else 0.0


def f1(y_true, y_pred) -> float:
    # Our main metric: 2 * precision * recall / (precision + recall).
    # 0.0 if precision and recall are both 0.
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    denom = p + r
    return 2.0 * p * r / denom if denom > 0 else 0.0


def all_metrics(y_true, y_pred) -> dict:
    # Everything in one go, so the confusion matrix is only counted once.
    # Keys: TP, FP, FN, TN, accuracy, precision, recall, f1.
    TP, FP, FN, TN = confusion_matrix(y_true, y_pred)
    p = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    r = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
    total = TP + FP + FN + TN
    acc = (TP + TN) / total if total > 0 else 0.0
    return {
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
        "accuracy":  acc,
        "precision": p,
        "recall":    r,
        "f1":        f,
    }


def print_report(y_true, y_pred, label: str = "Model") -> None:
    # Prints the four scores and the confusion matrix, with label on top.
    m = all_metrics(y_true, y_pred)
    print(f"\n{'=' * 50}")
    print(f"  {label}")
    print(f"{'=' * 50}")
    print(f"  Accuracy  : {m['accuracy']:.4f}")
    print(f"  Precision : {m['precision']:.4f}")
    print(f"  Recall    : {m['recall']:.4f}")
    print(f"  F1        : {m['f1']:.4f}  <- main metric")
    print(f"\n  Confusion matrix (rows=true, cols=pred):")
    print(f"              Pred 0   Pred 1")
    print(f"  Actual 0  {m['TN']:8d} {m['FP']:8d}")
    print(f"  Actual 1  {m['FN']:8d} {m['TP']:8d}")
    print(f"{'=' * 50}\n")


# Self-test when this file is run on its own.
if __name__ == "__main__":
    # A small example we worked out by hand.
    # 10 days: 4 rainy, 6 dry. We catch 3 of the 4 rainy days, raise 1 false
    # alarm, and get 5 of the 6 dry days right.
    #
    #  true : [1,1,1,1, 0,0,0,0,0,0]
    #  pred : [1,1,1,0, 1,0,0,0,0,0]
    #
    # TP=3  FP=1  FN=1  TN=5
    # accuracy  = (3+5)/10 = 0.80
    # precision = 3/(3+1)  = 0.75
    # recall    = 3/(3+1)  = 0.75
    # f1        = 2*0.75*0.75/(0.75+0.75) = 0.75

    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]

    m = all_metrics(y_true, y_pred)
    print("Self-test results:")
    print(f"  TP={m['TP']}  FP={m['FP']}  FN={m['FN']}  TN={m['TN']}")
    print(f"  accuracy  = {m['accuracy']:.4f}   expected 0.8000")
    print(f"  precision = {m['precision']:.4f}   expected 0.7500")
    print(f"  recall    = {m['recall']:.4f}   expected 0.7500")
    print(f"  f1        = {m['f1']:.4f}   expected 0.7500")

    tol = 1e-9
    assert abs(m["accuracy"]  - 0.8)  < tol, "accuracy mismatch"
    assert abs(m["precision"] - 0.75) < tol, "precision mismatch"
    assert abs(m["recall"]    - 0.75) < tol, "recall mismatch"
    assert abs(m["f1"]        - 0.75) < tol, "f1 mismatch"
    print("\nAll assertions passed.")

    print_report(y_true, y_pred, label="Self-test example")

    # Edge cases.
    # Every prediction right: F1 should be exactly 1.
    y_all_correct = [1, 1, 0, 0]
    m2 = all_metrics(y_all_correct, y_all_correct)
    assert m2["f1"] == 1.0, "perfect prediction should give F1=1.0"

    # Never predicting rain: no division by zero, F1 is 0.
    y_true3 = [1, 1, 0, 0]
    y_pred3 = [0, 0, 0, 0]
    m3 = all_metrics(y_true3, y_pred3)
    assert m3["f1"] == 0.0, "all-negative prediction should give F1=0.0"

    print("Edge-case assertions passed.")
