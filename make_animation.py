"""make_animation.py - the animation at the top of our website.

1. Trains 10 networks epoch by epoch and saves the mean results in data/learning_epochs.csv.
2. Draws one picture for every 4th epoch and saves them as results/learning_animation.gif.
Run it on your computer with:   python make_animation.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.neural_network import MLPClassifier

from tools import STYLE, load_images, make_training_set

EPOCHS = 400
plt.rcParams.update(STYLE)


def follow_learning(random_state):
    """Train one network (256 neurons, 400 images, 30% wrong labels). Returns one row of results per epoch."""
    X_train, X_test, y_train, y_test = load_images()
    X, y, is_wrong = make_training_set(X_train, y_train, 400, 30, random_state)
    network = MLPClassifier(hidden_layer_sizes=(256,), random_state=random_state)
    rows = []
    for epoch in range(1, EPOCHS + 1):
        network.partial_fit(X, y, classes=range(10))        # ONE more epoch (fit would start again from zero)
        rows.append({"epoch": epoch,
                     "train_accuracy": 100 * network.score(X, y),
                     "test_accuracy": 100 * network.score(X_test, y_test),
                     "memorised": 100 * np.mean(network.predict(X[is_wrong]) == y[is_wrong])})
    return pd.DataFrame(rows)


def draw_animation(curve, path):
    """Draw the three lines a little longer in every picture and save all pictures as one GIF."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.set_xlim(0, EPOCHS)
    ax.set_ylim(0, 103)
    ax.set_xlabel("epoch (how many times the network saw all its training images)")
    ax.set_ylabel("%")
    names = {"train_accuracy": "training accuracy", "test_accuracy": "test accuracy (new images)",
             "memorised": "wrong labels learned by heart"}
    lines = {column: ax.plot([], [], linewidth=2.5, label=name)[0] for column, name in names.items()}
    ax.legend(loc="lower right")
    best = curve["test_accuracy"].idxmax()                  # the row with the highest test accuracy

    def draw(last):
        for column, line in lines.items():
            line.set_data(curve["epoch"][:last], curve[column][:last])
        phase = "learning" if last <= best + 1 else "learning by heart"
        ax.set_title(f"Epoch {last}: {phase}. Test accuracy {curve['test_accuracy'][last - 1]:.0f}%")

    pictures = list(range(4, EPOCHS + 1, 4)) + [EPOCHS] * 30         # the last picture stays for 3 seconds
    FuncAnimation(fig, draw, frames=pictures).save(path, writer=PillowWriter(fps=10), dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    all_networks = pd.concat([follow_learning(random_state) for random_state in range(10)])
    curve = all_networks.groupby("epoch").mean().reset_index()       # the mean of the 10 networks
    curve.to_csv("data/learning_epochs.csv", index=False)
    draw_animation(curve, "results/learning_animation.gif")
    print(curve.loc[[0, curve["test_accuracy"].idxmax(), EPOCHS - 1]].round(1))
