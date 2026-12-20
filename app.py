"""app.py - our final project website. Run it on your computer with:   streamlit run app.py

The six sections are the six parts of our presentation, from top to bottom.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

from tools import FEATURES, SETTINGS, STYLE, add_columns, load_data, load_images, make_training_set, one_setting, train_network

st.set_page_config(page_title="When does a neural network learn by heart?", page_icon="🧠")
st.markdown("<style>.block-container {max-width: 950px}</style>", unsafe_allow_html=True)     # a wider page for the projector
plt.rcParams.update(STYLE)                                  # the same colours in all charts
SIZE_COLOURS = {8: "#b3a5f3", 64: "#7f66ea", 256: "#3f2a9e"}     # a bigger network = a darker colour


@st.cache_data                          # read and clean the data ONCE, not on every click
def get_data():
    return load_data(), pd.read_csv("data/experiments.csv"), pd.read_csv("data/classic_models.csv")


@st.cache_resource                      # train the models ONCE
def train_models(data):
    """Linear regressions that predict the accuracy of a network from its settings.

    All 10 repeats of one setting go to the SAME side of the split (that is what groups= does).
    Returns the two models and the average errors over 20 different splits.
    """
    groups = data.groupby(SETTINGS).ngroup()                # every setting gets a number
    splits = GroupShuffleSplit(n_splits=20, test_size=0.25, random_state=0)
    errors = []
    for train_rows, test_rows in splits.split(data, groups=groups):
        train, test = data.iloc[train_rows], data.iloc[test_rows]
        model = LinearRegression().fit(train[FEATURES], train["test_accuracy"])
        baseline = DummyRegressor(strategy="mean").fit(train[FEATURES], train["test_accuracy"])     # "always guess the mean"
        errors.append([mean_absolute_error(test["test_accuracy"], model.predict(test[FEATURES])),
                       mean_absolute_error(test["test_accuracy"], baseline.predict(test[FEATURES]))])
    # for the visitors we train once more, on all rows
    final = {target: LinearRegression().fit(data[FEATURES], data[target]) for target in ["train_accuracy", "test_accuracy"]}
    return final, np.mean(errors, axis=0)


@st.cache_data                          # the same settings twice -> the network is trained only once
def train_one(*settings):
    network, row = train_network(*settings, random_state=0)
    _, X_test, _, y_test = load_images()
    return row, X_test, y_test, network.predict(X_test)


data, raw, classic = get_data()
repeats = data[data["random_state"] < 10]                   # the planned experiments (the 200 random networks start at 100)
normal = repeats[(repeats["alpha"] == 0.0001) & (~repeats["early_stopping"])]      # networks with no "medicine"
wanted = dict(train_size=400, wrong_labels=30)              # our main example: 400 images, 30% wrong labels
big = one_setting(normal, **wanted, hidden=256)             # the 10 big networks with no "medicine"
before = big["test_accuracy"].to_numpy()
stopped = one_setting(repeats, **wanted, hidden=256, alpha=0.0001, early_stopping=True)["test_accuracy"]

st.title("When does a neural network learn by heart?")
st.caption("Final project · Introduction to Python and ML · Team 1: Bartosz, Nikolaos, Vladyslav")
col1, col2, col3 = st.columns(3)
col1.metric("Neural networks we trained", len(raw))
col2.metric("Wrong labels learned by heart", f"{big['memorised'].mean():.0f}%")
col3.metric("Test accuracy with early stopping", f"{stopped.mean():.0f}%", f"{stopped.mean() - before.mean():+.0f} points")
st.caption("The last two numbers: 256 neurons, 400 training images, 30% wrong labels, mean of 10 networks. "
           f"Without early stopping the test accuracy is {before.mean():.0f}%.")

# ---------------------------------------------------------------- 1. the question (1 min)
st.header("1️⃣ Our question")
st.markdown("""
A student can learn all the answers from old exams by heart and still fail the new exam. A neural network can do the same.
This is called **overfitting**: the network learns details of the training images that do not help with new images.

**Question:** when does a neural network memorise the training data instead of learning, and how can we stop it?

**What we expected (our hypothesis, written before the experiments):**
1. The gap between training and test accuracy is biggest with few images and a big network.
2. With wrong labels in the training data, a big network loses more than a small one.
3. Regularisation (`alpha`), early stopping and a smaller network all help.
""")

st.subheader("Watch a network learn by heart")
st.image("results/learning_animation.gif")                  # made by make_animation.py on our computer
epochs = pd.read_csv("data/learning_epochs.csv").set_index("epoch")
best, last = epochs["test_accuracy"].idxmax(), epochs.index[-1]
st.info(f"""
**First it learns, then it memorises.** The test accuracy is best in epoch {best}: {epochs.loc[best, "test_accuracy"]:.0f}%.
Then the network starts to repeat our wrong labels. In epoch {last} it repeats {epochs.loc[last, "memorised"]:.0f}% of them,
and the test accuracy falls to {epochs.loc[last, "test_accuracy"]:.0f}%.
""")
st.caption("256 neurons, 400 training images, 30% of them with a wrong label. Mean of 10 networks. "
           "We use the test images here only to show what happens, not to choose the best epoch.")

# ---------------------------------------------------------------- 2. the data (2 min)
st.divider()
st.header("2️⃣ Our data")
st.markdown(f"""
We made the data ourselves: we trained **{len(raw)} neural networks** that read handwritten digits (8 x 8 pixels, from scikit-learn).
**One row = one network**: its settings and its results.

- **Test set:** 450 images, always the same, never used for training.
- **Training set:** we take only 50 to 1 300 images and give a wrong label to 0% to 50% of them on purpose.
- **Repeats:** every planned setting is trained with 10 different `random_state` values, because one result can be luck.
- **200 extra networks** with random settings, so that our model in section 4 sees many combinations.
""")
st.subheader("How we tricked the networks")
X_train, _, y_train, _ = load_images()
images, given, is_wrong = make_training_set(X_train, y_train, train_size=400, wrong_labels=30, random_state=0)
_, real, _ = make_training_set(X_train, y_train, train_size=400, wrong_labels=0, random_state=0)      # the same images, correct labels
fig, axes = plt.subplots(1, 8, figsize=(10, 1.9))
for ax, number in zip(axes, np.flatnonzero(is_wrong)):      # the first 8 images with a wrong label
    ax.imshow(images[number].reshape(8, 8), cmap="gray_r")
    ax.set_title(f"really {real[number]}\nwe said {given[number]}", fontsize=10)
    ax.axis("off")
st.pyplot(fig)
st.caption("Nobody can learn a rule from these random labels. A network that repeats them has learned them by heart.")

st.subheader("Our table")
st.write(f"After cleaning: {len(data)} rows, {data.shape[1]} columns")
st.dataframe(data[SETTINGS + ["random_state", "train_accuracy", "test_accuracy", "gap", "memorised"]].head(10).round(
    {"train_accuracy": 1, "test_accuracy": 1, "gap": 1}))
st.markdown(f"""
**What we cleaned:**
- {len(raw) - len(data)} duplicates: two of our experiments used some of the same settings.
- {(~data["finished"]).sum()} networks stopped at the limit of 1 000 epochs before they were finished. We **kept** them. Section 6 explains why.
- New columns: `gap` = training accuracy − test accuracy, and the sizes counted in doublings (50 → 100 → 200...).
""")

# ---------------------------------------------------------------- 3. what the data shows (2 min)
st.divider()
st.header("3️⃣ What the data shows")
st.dataframe(data[["train_accuracy", "test_accuracy", "gap", "memorised"]].describe().round(1))      # mean, std, median (50%)...

st.subheader("More images, smaller gap")
hidden = st.selectbox("Size of the network (neurons in the hidden layer)", [8, 64, 256], index=1)      # this chart changes
curve = one_setting(normal, wrong_labels=0, hidden=hidden).groupby("train_size")[["train_accuracy", "test_accuracy"]].mean()
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(curve.index, curve["train_accuracy"], "o-", label="training accuracy")
ax.plot(curve.index, curve["test_accuracy"], "o-", label="test accuracy")
ax.fill_between(curve.index, curve["test_accuracy"], curve["train_accuracy"], color="gray", alpha=0.15, label="the gap = overfitting")
ax.set_xscale("log")
ax.set_xticks(curve.index, [str(size) for size in curve.index])
ax.minorticks_off()
ax.set_xlabel("number of training images")
ax.set_ylabel("accuracy (%)")
ax.set_ylim(70, 102)
ax.set_title(f"Correct labels, {hidden} neurons, mean of 10 networks")
ax.legend(loc="lower right")
st.pyplot(fig)
gaps = one_setting(normal, wrong_labels=0).groupby(["hidden", "train_size"])["gap"].mean()
st.info(f"""
With 50 images the gap is {gaps[8, 50]:.0f} points for 8 neurons and {gaps[256, 50]:.0f} points for 256 neurons.
With 1 300 images it is only {gaps[8, 1300]:.0f} and {gaps[256, 1300]:.0f} points.
So few images do cause overfitting, but **a bigger network did not make it worse** when all the labels were correct.
""")

st.subheader("Wrong labels show who learns by heart")
noisy = one_setting(normal, train_size=400)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for size in [8, 64, 256]:
    means = noisy[noisy["hidden"] == size].groupby("wrong_labels")[["test_accuracy", "memorised"]].mean()
    axes[0].plot(means.index, means["test_accuracy"], "o-", color=SIZE_COLOURS[size], label=f"{size} neurons")
    axes[1].plot(means.index[1:], means["memorised"].iloc[1:], "o-", color=SIZE_COLOURS[size], label=f"{size} neurons")      # 0% wrong: nothing to memorise
axes[0].set_title("Test accuracy")
axes[0].set_ylabel("accuracy (%)")
axes[1].set_title("Wrong labels that the network repeats")
axes[1].set_ylabel("% of the wrong labels")
for ax in axes:
    ax.set_xlabel("wrong labels in the training data (%)")
    ax.set_ylim(0, 103)
    ax.legend()
fig.tight_layout()
st.pyplot(fig)
at30 = noisy[noisy["wrong_labels"] == 30].groupby("hidden")[["test_accuracy", "memorised"]].mean()
st.info(f"""
400 images, 30% wrong labels: the network with 256 neurons repeats **{at30.loc[256, "memorised"]:.0f}%** of our wrong labels.
It learned them by heart. The network with 8 neurons repeats only {at30.loc[8, "memorised"]:.0f}%, and reads new digits better:
{at30.loc[8, "test_accuracy"]:.0f}% instead of {at30.loc[256, "test_accuracy"]:.0f}%.
""")

st.subheader("How can we stop it? Three t-tests")
medicines = {
    "alpha = 1": dict(hidden=256, alpha=1.0, early_stopping=False),
    "early stopping": dict(hidden=256, alpha=0.0001, early_stopping=True),
    "8 neurons": dict(hidden=8, alpha=0.0001, early_stopping=False),
}
table = []
for name, settings in medicines.items():
    after = one_setting(repeats, **wanted, **settings)["test_accuracy"].to_numpy()
    result = stats.ttest_rel(after, before)                 # paired: the same random_state = the same images and wrong labels
    table.append({"what we changed": name, "test accuracy (%)": after.mean(), "better by (points)": (after - before).mean(), "p-value": result.pvalue})
table = pd.DataFrame(table)

# one chart for each method
sick = one_setting(repeats, **wanted)                       # all our networks with 400 images and 30% wrong labels
charts = {
    "alpha (256 neurons)": sick[(sick["hidden"] == 256) & (~sick["early_stopping"])].groupby("alpha"),
    "early stopping (256 neurons)": sick[(sick["hidden"] == 256) & (sick["alpha"] == 0.0001)].groupby("early_stopping"),
    "size of the network (neurons)": sick[(sick["alpha"] == 0.0001) & (~sick["early_stopping"])].groupby("hidden"),
}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, (name, groups) in zip(axes, charts.items()):
    means = groups[["train_accuracy", "test_accuracy"]].mean()
    places = range(len(means))
    ax.plot(places, means["train_accuracy"], "o-", label="training accuracy")
    ax.plot(places, means["test_accuracy"], "o-", label="test accuracy")
    ax.set_xticks(places, [str(value) for value in means.index])
    ax.set_xlabel(name)
    ax.set_ylim(40, 103)
    ax.legend(loc="lower left")
axes[0].set_ylabel("accuracy (%)")
fig.suptitle("400 images, 30% wrong labels, mean of 10 networks")
fig.tight_layout()
st.pyplot(fig)
st.markdown("Here, almost 100% accuracy on the training images is a warning, not a success: about one label in three is wrong, so a network that gets them all right has memorised the mistakes.")
st.dataframe(table.style.format({"test accuracy (%)": "{:.1f}", "better by (points)": "{:.1f}", "p-value": "{:.1e}"}), hide_index=True)
st.caption("5.7e-09 means 0.0000000057. The table compares with the network with 256 neurons and no method: "
           f"{before.mean():.1f}%.")
st.markdown("""
**H₀:** the change makes no difference, the mean test accuracy stays the same.
All three p-values are far below 0.05 (and below 0.05 / 3 = 0.017, the stricter limit for three tests), so we reject H₀.

We use a **paired** t-test because networks with the same `random_state` saw the same images and the same wrong labels.
""")
st.success("**In plain words:** with 400 images and 30% wrong labels, every method gives better test accuracy: early stopping about 13 points, alpha = 1 about 12 and a smaller network about 7. Differences this big would almost never happen just by luck.")

# ---------------------------------------------------------------- 4. our model (2 min)
st.divider()
st.header("4️⃣ Our model")
st.markdown("""
Our CSV is also training data! A **linear regression** predicts the test accuracy of a network **from its settings**, before we train it.
We chose it because it is simple: we can see how much each setting changes the result.
""")
models, (model_error, baseline_error) = train_models(data)
col1, col2 = st.columns(2)
col1.metric("Our model: average error (MAE)", f"{model_error:.1f} points")
col2.metric("Baseline: always the mean", f"{baseline_error:.1f} points")
st.markdown(f"""
In practice: when our model says 85%, the real accuracy is usually {model_error:.0f} points or so higher or lower.
The baseline always guesses the mean and is wrong by about {baseline_error:.0f} points.

**The split:** 25% of the settings are the test data. All 10 repeats of one setting are on the same side, otherwise the model would
see almost the same row in training and in the test. The errors are the mean of 20 different splits.
""")
st.subheader("Which setting matters most?")
start = {"train_size": 400, "wrong_labels": 30, "hidden": 64, "alpha": 0.0001, "early_stopping": False}
changes = [                                                 # we change ONE thing and ask the model for the difference
    ("wrong labels: 0% → 50%", {"wrong_labels": 0}, {"wrong_labels": 50}),
    ("training images: 100 → 1 300", {"train_size": 100}, {"train_size": 1300}),
    ("neurons: 8 → 256", {"hidden": 8}, {"hidden": 256}),
    ("alpha: 0.0001 → 1", {"alpha": 0.0001}, {"alpha": 1.0}),
    ("early stopping with 100 images", {"train_size": 100}, {"train_size": 100, "early_stopping": True}),
    ("early stopping with 1 300 images", {"train_size": 1300}, {"train_size": 1300, "early_stopping": True}),
]
effects = []
for name, first, second in changes:
    two_rows = add_columns(pd.DataFrame([{**start, **first}, {**start, **second}]))
    answer = models["test_accuracy"].predict(two_rows[FEATURES])
    effects.append({"what we change": name, "change of test accuracy (points)": answer[1] - answer[0]})
st.dataframe(pd.DataFrame(effects).style.format({"change of test accuracy (points)": "{:+.0f}"}), hide_index=True)
st.caption("What our model says, starting from 400 images, 30% wrong labels, 64 neurons, alpha 0.0001 and no early stopping.")
st.markdown(f"""
**Wrong labels and early stopping matter most.** Early stopping is dangerous with few images and useful with many.

**Careful:** for the size of the network our model is wrong here. It says that 256 neurons are better than 8 ({effects[2]["change of test accuracy (points)"]:+.0f} points),
but the experiment in section 3 shows the opposite ({at30.loc[256, "test_accuracy"]:.0f}% against {at30.loc[8, "test_accuracy"]:.0f}%).
One linear regression mixes all our networks. With correct labels or with early stopping the bigger networks were better, and this hides the opposite effect.
""")

st.subheader("The same small data for other models")
small = classic[(classic["train_size"] == 400)].groupby(["model", "wrong_labels"])["test_accuracy"].mean().unstack()
for size in [8, 256]:
    small.loc[f"Neural network ({size} neurons)"] = noisy[noisy["hidden"] == size].groupby("wrong_labels")["test_accuracy"].mean()[[0, 30]]
small.columns = ["correct labels", "30% wrong labels"]
st.dataframe(small.style.format("{:.1f}"))
st.markdown("Test accuracy in %, 400 training images. The SVM wins, and wrong labels hurt it the least.")

st.subheader("Our Keras network (part I)")
keras_results = json.loads(Path("results/keras_results.json").read_text())         # made by keras_part.ipynb on our computer
col1, col2, col3 = st.columns(3)
col1.metric("CNN with Dropout", f"{100 * keras_results['keras_score']:.1f}%")
col2.metric("CNN without Dropout", f"{100 * keras_results['keras_score_without_dropout']:.1f}%")
col3.metric(f"Best scikit-learn model: {keras_results['sklearn_model']}", f"{100 * keras_results['sklearn_score']:.1f}%")
st.caption(f"Test accuracy. Network: {keras_results['network']} · {keras_results['train_images']} training images · "
           f"{keras_results['epochs']} epochs · CNN scores are the mean of 5 random starts · trained in keras_part.ipynb")
st.image("results/keras_learning_curve.png")
best, loss = keras_results["best_epoch"], keras_results["val_loss"]
st.markdown(f"""
Dots = training loss, line = validation loss (300 other images that the network does not learn from).

- **Without Dropout** the validation loss is lowest in epoch {best["without Dropout"]} ({loss["without Dropout"]["lowest"]:.2f}) and then goes up to
  {loss["without Dropout"]["last"]:.2f}, while the training loss falls almost to 0. From there the network only learns by heart.
- **With Dropout** the lowest point comes later, in epoch {best["with Dropout"]}, and it is lower ({loss["with Dropout"]["lowest"]:.2f}).
  Dropout slows overfitting down, but does not stop it: at the end the loss is {loss["with Dropout"]["last"]:.2f}.
- **Test accuracy:** the three models are almost equal. With 450 test images the noise (one standard deviation) is about
  {100 * keras_results["noise"]:.1f} points. Our differences are smaller, so we cannot say that one model is better.
""")

# ---------------------------------------------------------------- 5. try it yourself (1.5 min)
st.divider()
st.header("5️⃣ Try it yourself")
st.markdown("Choose the settings. Our model predicts the result. Then train the network and check if the model was right.")
col1, col2 = st.columns(2)
train_size = col1.select_slider("Training images", [100, 200, 400, 800, 1300], value=400)
wrong_labels = col1.slider("Wrong labels (%)", 0, 50, 30, step=10)
neurons = col2.select_slider("Neurons in the hidden layer", [8, 16, 32, 64, 128], value=64)
alpha = col2.select_slider("alpha (regularisation)", [0.0001, 0.001, 0.01, 0.1, 1.0], value=0.0001)
early_stopping = col2.checkbox("Early stopping")

new_row = add_columns(pd.DataFrame([{"train_size": train_size, "wrong_labels": wrong_labels, "hidden": neurons,
                                     "alpha": alpha, "early_stopping": early_stopping}]))      # a table with ONE row
predicted = {name: float(np.clip(model.predict(new_row[FEATURES])[0], 0, 100)) for name, model in models.items()}
col1, col2 = st.columns(2)
col1.metric("Predicted training accuracy", f"{predicted['train_accuracy']:.0f}%")
col2.metric("Predicted test accuracy", f"{predicted['test_accuracy']:.0f}%")

if st.button("Train this network now"):
    with st.spinner("Training..."):
        row, X_test, y_test, answers = train_one(train_size, wrong_labels, neurons, alpha, early_stopping)
    col1, col2 = st.columns(2)
    col1.metric("Real training accuracy", f"{row['train_accuracy']:.0f}%")
    col2.metric("Real test accuracy", f"{row['test_accuracy']:.0f}%")
    mistakes = np.flatnonzero(answers != y_test)
    st.markdown(f"The network got **{len(mistakes)} of {len(y_test)}** test images wrong. The first ones:")
    fig, axes = plt.subplots(1, 8, figsize=(10, 1.8))
    for ax in axes:
        ax.axis("off")
    for ax, number in zip(axes, mistakes):
        ax.imshow(X_test[number].reshape(8, 8), cmap="gray_r")
        ax.set_title(f"it says {answers[number]}\nreally {y_test[number]}", fontsize=9)
    st.pyplot(fig)

# ---------------------------------------------------------------- 6. is our result real? (1.5 min)
st.divider()
st.header("6️⃣ Is our result real?")
early = data[data["early_stopping"]].groupby("train_size")["test_accuracy"].mean()
st.markdown(f"""
- **Our hypothesis was only partly right.** Few images and wrong labels cause overfitting. But with correct labels, bigger networks
  had a *smaller* gap than the network with 8 neurons.
- **What surprised us:** early stopping can also destroy a network. With 400 images and wrong labels it was the best medicine.
  With only 100 images the networks with early stopping reach {early[100]:.0f}% on average. Early stopping keeps 10% of the
  images for checking. From 100 images that is only 10, and the training stops before the network learns anything.
- **What the AI got wrong:** we used Claude to write the code. Its first version of `load_data()` removed every network that had not finished in
  1 000 epochs. That looked like normal cleaning, but it deleted {100 * (~data["finished"]).mean():.0f}% of the rows, and for some settings
  of the small network no rows were left. The empty cells in our table showed the problem. Now we keep these networks.
- **Our t-tests check only one example** (400 images, 30% wrong labels). With other settings the methods can help less or even hurt, like early stopping with 100 images.
- **Limitations of our data:** one kind of images (small digits), one hidden layer, and wrong labels that are completely random.
  Real mistakes are not random: people mix up 4 and 9 more often than 0 and 1.
- **Limitations of our model:** a straight line is too simple. For the size of the network it even gives the wrong direction (section 4). It can predict more than 100%, so we cut the prediction at 0 and 100.
  It knows nothing about settings outside our experiments.
- **We chose alpha = 1 after we saw the test results** of five values. It is better to choose it on separate validation images,
  so the real improvement can be a little smaller.
- **With more time we would** try networks with more layers, bigger pictures, and more random starts for the CNN.
""")
- **Our idea for the future:** test the same methods on real economic data, for example predicting which bank loans will not be repaid. There, overfitting to old data could cost a bank real money.

# ---------------------------------------------------------------- the authors
st.divider()
st.markdown("**Created by Vladyslav, Bartosz and Nikolaos** (Team 1)")
st.caption("Final project · Introduction to Python and Machine Learning · December 2026 · "
           "We used an AI assistant (Claude). Who did what: see README.md in our GitHub repository.")
