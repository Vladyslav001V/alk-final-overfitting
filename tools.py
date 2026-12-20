"""tools.py - our data and our helper functions."""
import time
import warnings

import numpy as np
import pandas as pd
from cycler import cycler
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# One setting = these 5 columns. Together with random_state they describe one network.
SETTINGS = ["train_size", "wrong_labels", "hidden", "alpha", "early_stopping"]
# The input columns of our linear regression (made in add_columns)
FEATURES = ["size_doublings", "wrong_labels", "hidden_doublings", "alpha_power", "stop_early", "early_x_size", "wrong_x_hidden"]
# The look of all our charts: blue = training, orange = test, green = learned by heart
STYLE = {"axes.prop_cycle": cycler(color=["#257de0", "#f47230", "#00b894"]), "axes.grid": True, "grid.alpha": 0.3,
         "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False}


def load_images():
    """The digits, split into a training part (1 347 images) and a test part (450 images)."""
    digits = load_digits()
    images = digits.data / 16                               # pixels 0-16 -> 0-1
    return train_test_split(images, digits.target, test_size=0.25, random_state=0, stratify=digits.target)


def make_training_set(X_train, y_train, train_size, wrong_labels, random_state):
    """Take a small random part of the training images and give wrong labels to some of them.

    Returns the images, the labels the network will see, and True/False: is this label wrong?
    """
    random = np.random.default_rng(random_state)            # the same random_state -> the same images and the same mistakes
    chosen = random.permutation(len(X_train))[:train_size]
    X, y = X_train[chosen], y_train[chosen].copy()
    is_wrong = np.zeros(train_size, dtype=bool)
    is_wrong[:round(train_size * wrong_labels / 100)] = True
    y[is_wrong] = (y[is_wrong] + random.integers(1, 10, is_wrong.sum())) % 10      # + 1..9 -> always a different digit
    return X, y, is_wrong


def train_network(train_size, wrong_labels, hidden, alpha, early_stopping, random_state):
    """Train ONE network. Returns the network and one row of results (accuracy in %)."""
    X_train, X_test, y_train, y_test = load_images()
    X, y, is_wrong = make_training_set(X_train, y_train, train_size, wrong_labels, random_state)
    network = MLPClassifier(hidden_layer_sizes=(hidden,), alpha=alpha, early_stopping=early_stopping,
                            max_iter=1000, random_state=random_state)
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)     # we save the number of epochs instead of printing a warning
        network.fit(X, y)
    row = {
        "train_size": train_size, "wrong_labels": wrong_labels, "hidden": hidden, "alpha": alpha,
        "early_stopping": early_stopping, "random_state": random_state,
        "train_accuracy": 100 * network.score(X, y),            # on the labels it saw, also the wrong ones
        "test_accuracy": 100 * network.score(X_test, y_test),   # the test labels are always correct
        # how many of the WRONG labels did the network repeat? = learned by heart
        "memorised": 100 * np.mean(network.predict(X[is_wrong]) == y[is_wrong]) if is_wrong.any() else np.nan,
        "epochs": network.n_iter_, "seconds": time.time() - start,
    }
    return network, row


def add_columns(data):
    """The columns that our linear regression uses. Also used for the visitor's row on the website."""
    data = data.copy()
    # Sizes grow by doubling (50, 100, 200...), so we count the doublings. The same idea for alpha, with x10.
    data["size_doublings"] = np.log2(data["train_size"])
    data["hidden_doublings"] = np.log2(data["hidden"])
    data["alpha_power"] = np.log10(data["alpha"])
    data["stop_early"] = data["early_stopping"].astype(int)             # True/False -> 1/0
    # Two columns multiplied: the effect of one setting depends on the other one
    data["early_x_size"] = data["stop_early"] * data["size_doublings"]          # early stopping is bad only with few images
    data["wrong_x_hidden"] = data["wrong_labels"] * data["hidden_doublings"]    # wrong labels hurt big networks more
    return data


def load_data(path="data/experiments.csv"):
    """Read our raw results, clean them, return one row per network."""
    data = pd.read_csv(path)
    data = data.drop_duplicates(subset=SETTINGS + ["random_state"])     # two experiments share some settings -> keep one
    # We KEEP networks that reached the limit of 1000 epochs. Removing them would delete 1/3 of the rows, mostly small networks.
    data["finished"] = data["epochs"] < 1000
    data["gap"] = data["train_accuracy"] - data["test_accuracy"]        # a big gap = overfitting
    data = add_columns(data)
    return data.reset_index(drop=True)


def one_setting(data, **wanted):
    """The rows with the settings we ask for, e.g. one_setting(data, train_size=400, hidden=64)."""
    for column, value in wanted.items():
        data = data[data[column] == value]
    return data.sort_values("random_state")
