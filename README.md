# When does a neural network learn by heart?

Final project, Introduction to Python and Machine Learning. Topic 15 (overfitting), Team 1: Bartosz, Nikolaos, Vladyslav.

## Our question

When does a neural network memorise the training data instead of learning, and how can we stop it?

## Our hypothesis

Written before we ran the experiments:

1. The gap between training and test accuracy is biggest with few training images and a big network.
2. When some training labels are wrong, a big network learns the wrong labels by heart, so its test accuracy falls more than the test accuracy of a small network.
3. All three ways of fighting it (`alpha`, early stopping, a smaller network) improve the test accuracy.

## Our data

We produced the data ourselves. One row in `data/experiments.csv` is one trained neural network: its settings and its results.
The images come from `load_digits()` in scikit-learn (1 797 handwritten digits, 8 x 8 pixels).

How we collected it:

- 25% of the images (450) are the test set. It is the same for every network and no network is trained on it.
- From the other 1 347 images we take a small random part for training (50 to 1 300 images).
- We give a random wrong label to 0% to 50% of the training images. The test labels are always correct.
- We train a scikit-learn `MLPClassifier` and save the result. Every planned setting is repeated with 10 different `random_state` values.
- We also train 200 networks with random settings, and logistic regression and SVM on the same small data (`data/classic_models.csv`).

## Who did what

| Name | Work |
|---|---|
| Vladyslav | Planned the project with the AI assistant (Claude), asked for the animation and the new design, checked the website, published it on GitHub and Streamlit. Claude wrote the code.|
| Bartosz | Checked the t-test results against the table and rewrote the In plain words sentence, added a limitation to section 6, reviewed the website and the code. |
| Nikolaos |  Rewrote the training accuracy sentence in section 3 in my own words, added an idea for future work to section 6, reviewed the website and the code. | |

We used an AI assistant (Claude) to write the code and to draft the texts, also the hypothesis. What it got wrong is in section 6 of the website.

## Run it yourself

```
pip install -r requirements.txt
streamlit run app.py
```

`python experiments.py` trains all the networks again and writes the two CSV files.
`keras_part.ipynb` trains the Keras networks. It needs `pip install tensorflow` (or PyTorch) and is not used by the website.

## Files

| File | What it does |
|---|---|
| `app.py` | the website |
| `tools.py` | `load_data()` (cleaning) and the function that trains one network |
| `experiments.py` | trains all the networks and saves the CSV files |
| `make_animation.py` | trains 10 networks epoch by epoch and draws the animation |
| `keras_part.ipynb` | the Keras CNN with and without Dropout |
| `data/` | our results, one row per network |
| `results/` | the animation, the learning curve, the scores and the Keras model |
