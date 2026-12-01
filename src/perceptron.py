# AI use: This file was created by Jenzzo Joyosa. Claude was used to assist in code optimization and comments.

# Averaged Perceptron for issue #24.
#
# It works like knn.py and naive_bayes.py: fit(X_train, y_train) trains it,
# and predict(X) gives back 0 (dry) or 1 (rainy) for each day.
#
# How it trains:
# - The labels become -1 and +1, and the weights and bias start at zero.
# - Every epoch goes over the training days in a new shuffled order. The seed
#   is fixed, so the same settings always give the same model.
# - When it gets a day wrong, it moves the weights toward the right answer:
#   w = w + lr * y * x and b = b + lr * y.
# - After every training step, right or wrong, the current weights are added
#   to a running sum. At the end the sum is divided by the number of training
#   steps (N * epochs), and the model predicts with that average. This is the
#   averaged Perceptron of Freund & Schapire (1999). The last weights jump
#   around a lot on data that a straight line can't fully separate, and the
#   average is much steadier.
# - It uses the z-scores from the training years, the same as KNN.
#
# Run from the project root:
#     python src/perceptron.py
#     python src/perceptron.py --epochs 15 --seed 42

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_scale import make_splits
from metrics import print_report


class AveragedPerceptron:
    # n_epochs: how many times it goes over the training days
    # lr:       learning rate, the size of each weight change. The weights
    #           start at zero, so lr only rescales them and never changes
    #           a prediction.
    # seed:     seed for the shuffling, so a run can be repeated exactly
    #
    # After fit(), self.w and self.b hold the averaged weights and bias.

    def __init__(self, n_epochs: int = 10, seed: int = 42, lr: float = 0.01):
        self.n_epochs = n_epochs
        self.lr       = lr
        self.seed     = seed
        self.w        = None
        self.b        = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        # X is the scaled feature matrix (one row per day), y the 0/1 labels.
        N, n_features = X.shape

        # The update rule needs -1 and +1 instead of 0 and 1.
        y_pm = np.where(y == 1, 1, -1).astype(np.float64)

        # Current weights and bias.
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0

        # Running sums for the average, and how many steps went into them.
        w_sum = np.zeros(n_features, dtype=np.float64)
        b_sum = 0.0
        count = 0

        rng = np.random.default_rng(self.seed)

        for epoch in range(self.n_epochs):
            # A new shuffled order each epoch, all from the same fixed seed.
            indices = rng.permutation(N)

            for i in indices:
                # Guess from the sign of w . x + b.
                activation = float(np.dot(w, X[i])) + b
                y_pred_pm  = 1.0 if activation >= 0 else -1.0

                # Only change the weights when the guess is wrong.
                if y_pred_pm != y_pm[i]:
                    w = w + self.lr * y_pm[i] * X[i]
                    b = b + self.lr * y_pm[i]

                # Add to the sums after every step, not just after mistakes.
                w_sum = w_sum + w
                b_sum = b_sum + b
                count += 1

        # The final model is the average over all N * n_epochs steps.
        self.w = w_sum / count
        self.b = b_sum / count
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        # Rain (1) when w . x + b is at least 0, dry (0) otherwise.
        if self.w is None:
            raise RuntimeError("Call fit() before predict().")

        activations = X.dot(self.w) + self.b
        return (activations >= 0).astype(np.int32)


def _parse_args():
    # Reads --epochs and --seed from the command line. Defaults: 10 and 42.
    epochs = 10
    seed   = 42
    args   = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--epochs" and i + 1 < len(args):
            epochs = int(args[i + 1])
        if arg == "--seed" and i + 1 < len(args):
            seed = int(args[i + 1])
    return epochs, seed


if __name__ == "__main__":
    epochs, seed = _parse_args()

    # z-scores fitted on the training years only, like run.py and tune.py use.
    splits = make_splits(save=False, scaling="zscore")

    X_train = splits["X_train"]
    X_val   = splits["X_val"]
    y_train = splits["y_train"]
    y_val   = splits["y_val"]

    model = AveragedPerceptron(n_epochs=epochs, seed=seed)
    model.fit(X_train, y_train)

    # Scores on the validation years.
    y_pred_val = model.predict(X_val)
    print_report(y_val, y_pred_val,
                 label=f"Perceptron validation (epochs={epochs}, seed={seed})")

    # Train a second model with the same seed. It should predict the same days.
    model2 = AveragedPerceptron(n_epochs=epochs, seed=seed)
    model2.fit(X_train, y_train)
    y_pred2 = model2.predict(X_val)
    same = np.array_equal(y_pred_val, y_pred2)
    print(f"Same seed gives same result: {'Yes' if same else 'No'}")
