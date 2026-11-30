# KNN: Timosan
#
# I've used this knn to predict tomorrow's rain by comparing today's z-scored weather
# to past training days using minkowski distance, grabbing the k closest days,
# and letting them vote on whether tomorrow will rain or stay dry
#
# run from project root: python src/knn.py --k 61 --p 2

from __future__ import annotations

import argparse
import heapq
import os
import sys

import numpy as np

#this adds src/ to the path so we can import our own metrics and split files
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import print_report
from split_scale import make_splits


class KNNClassifier:
    def __init__(self, k: int = 61, p: float = 2.0) -> None:
        #this rejects booleans (True/False act like 1/0 in python), non-ints, and k < 1
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer")
        #this checks that p is an actual number and not a boolean
        if isinstance(p, bool) or not isinstance(p, (int, float, np.number)):
            raise ValueError("p must be a number greater than or equal to 1")
        #this rejects nan, infinity, and p < 1 since minkowski distance needs p >= 1
        if not np.isfinite(p) or p < 1:
            raise ValueError("p must be a number greater than or equal to 1")

        #this saves k and p and keeps training data empty until fit() runs
        self.k = int(k)
        self.p = float(p)
        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNNClassifier:
        #this turns X into float64 and wraps y as a numpy array
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        #this checks that X is a non-empty 2d array of rows and features
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non-empty two-dimensional array")
        #this checks that y is 1d and has one label per row in X
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be one-dimensional and match the rows in X")
        #this makes sure we arent asking for more neighbors than training rows
        if self.k > len(X):
            raise ValueError("k cannot be larger than the number of training rows")
        #this rejects nan or infinite values in X
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite numbers")

        #this stores the training data and returns self so we can chain fit()
        self.X_train = X
        self.y_train = y
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        #this stops predict() if fit() hasnt been called yet
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("fit must be called before predict")

        #this turns a single 1d row into a 1-row 2d array so the loop handles one or many days
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        #this checks that X has the same number of features as the training data
        if X.ndim != 2 or X.shape[1] != self.X_train.shape[1]:
            raise ValueError("X must have the same number of features used in fit")
        #this checks that there are no nan or infinite values before computing distances
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite numbers")

        #this collects one predicted label for each day in X
        predictions = []
        for sample in X:
            #this subtracts the day from every training row, takes |diff|^p, sums across
            #the features per row (axis=1), then takes the p-th root for minkowski distance
            distances = np.sum(
                np.abs(self.X_train - sample) ** self.p, axis=1
            ) ** (1.0 / self.p)

            #this gets the indices of the k smallest distances without sorting the whole array
            nearest_indices = heapq.nsmallest(
                self.k, range(len(distances)), key=distances.__getitem__
            )

            #this counts the neighbor votes and starts winner as the closest day
            #only switching on strict > means ties go to the closest neighbor
            vote_counts = {}
            winner = self.y_train[nearest_indices[0]]
            for index in nearest_indices:
                label = self.y_train[index]
                vote_counts[label] = vote_counts.get(label, 0) + 1
                if vote_counts[label] > vote_counts[winner]:
                    winner = label
            #this saves the winning label for this day
            predictions.append(winner)

        #this returns the predictions as a numpy array with the same dtype as y_train
        return np.asarray(predictions, dtype=self.y_train.dtype)


def main() -> None:
    #this reads optional --k and --p arguments from the command line
    parser = argparse.ArgumentParser(description="Run KNN on the validation split.")
    parser.add_argument("--k", type=int, default=61, help="number of neighbors")
    parser.add_argument("--p", type=float, default=2.0, help="Minkowski exponent")
    args = parser.parse_args()

    #this loads the time split without saving files, using z-scores from training years only
    splits = make_splits(save=False, scaling="zscore")
    #this creates the model, stores the training data, and predicts on validation
    model = KNNClassifier(k=args.k, p=args.p)
    model.fit(splits["X_train"], splits["y_train"])
    predictions = model.predict(splits["X_val"])

    #this prints the sample counts and validation scores without touching the test split
    print(f"Training samples: {len(splits['y_train'])}")
    print(f"Validation samples: {len(splits['y_val'])}")
    print_report(
        splits["y_val"], predictions,
        label=f"KNN validation (k={model.k}, p={model.p:g})",
    )


if __name__ == "__main__":
    main()
