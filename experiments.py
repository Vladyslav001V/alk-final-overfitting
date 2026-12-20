"""experiments.py - trains all our networks and saves the results. Run it on your computer: python experiments.py

The website does not run this file. It only reads the CSV files that this file makes.
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"          # one processor core per network: we train several networks at the same time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from tools import load_images, make_training_set, train_network

REPEATS = range(10)                          # 10 different random_state values for every setting
ALPHA = 0.0001                               # the normal value in scikit-learn = almost no regularisation


def all_settings():
    """The list of networks to train: (train_size, wrong_labels, hidden, alpha, early_stopping, random_state)."""
    jobs = []
    for seed in REPEATS:
        # 1. few or many images, small or big network
        for size in [50, 100, 200, 400, 800, 1300]:
            for hidden in [8, 64, 256]:
                jobs.append((size, 0, hidden, ALPHA, False, seed))
        # 2. more and more wrong labels
        for wrong in [0, 10, 20, 30, 40, 50]:
            for hidden in [8, 64, 256]:
                jobs.append((400, wrong, hidden, ALPHA, False, seed))
        # 3. fighting overfitting: 400 images, 30% wrong labels, a big network
        for alpha in [0.01, 0.1, 1.0, 10.0]:
            jobs.append((400, 30, 256, alpha, False, seed))
        jobs.append((400, 30, 256, ALPHA, True, seed))
    # 4. 200 networks with random settings, for our model about the models
    random = np.random.default_rng(0)
    for number in range(200):
        jobs.append((int(random.choice([100, 200, 400, 800, 1300])), int(random.choice([0, 10, 20, 30, 40, 50])),
                     int(random.choice([8, 16, 32, 64, 128, 256])), float(random.choice([0.0001, 0.001, 0.01, 0.1, 1.0])),
                     bool(random.integers(2)), 100 + number))
    return jobs


def train_classic(name, size, wrong, seed):
    """Logistic regression or SVM on exactly the same images and labels as our networks."""
    X_train, X_test, y_train, y_test = load_images()
    X, y, _ = make_training_set(X_train, y_train, size, wrong, seed)
    model = LogisticRegression(max_iter=5000) if name == "Logistic regression" else SVC()
    model.fit(X, y)
    return {"model": name, "train_size": size, "wrong_labels": wrong, "random_state": seed,
            "train_accuracy": 100 * model.score(X, y), "test_accuracy": 100 * model.score(X_test, y_test)}


if __name__ == "__main__":
    cores = max(1, os.cpu_count() // 2)      # half of the computer, so that we can still use it
    jobs = all_settings()
    rows = Parallel(n_jobs=cores)(delayed(train_network)(*job) for job in jobs)
    pd.DataFrame([row for _, row in rows]).round(4).to_csv("data/experiments.csv", index=False)

    classic = [(name, size, 0, seed) for name in ["Logistic regression", "SVM"] for size in [50, 100, 200, 400, 800, 1300] for seed in REPEATS]
    classic += [(name, 400, 30, seed) for name in ["Logistic regression", "SVM"] for seed in REPEATS]
    rows = Parallel(n_jobs=cores)(delayed(train_classic)(*job) for job in classic)
    pd.DataFrame(rows).round(4).to_csv("data/classic_models.csv", index=False)
    print(len(jobs), "networks and", len(classic), "classic models trained")
