"""Session 01 notebook: Géron (2nd edition), Chapter 1 (selected sections) and Chapter 3.

Follows the book's own notebooks (ageron/handson-ml2: 01_the_machine_learning_landscape.ipynb
and 03_classification.ipynb) with the book's data: OECD life satisfaction vs. IMF GDP per capita,
then the MNIST digits. Built by tools/build_notebooks.py.
"""
from build_notebooks import FOOTER, SETUP, code, header, md, save


def session01():
    rel = "notebooks/01_landscape_and_classification.ipynb"
    cells = [
        header("01", "The Machine Learning landscape and classification", "Chapters 1 and 3", "90 min", [
            "Train a model-based learner (linear regression) and an instance-based one (k-nearest neighbours).",
            "Explain parameters, hyperparameters, overfitting, underfitting and regularisation.",
            "Split data into training, validation and test sets, and tune a hyperparameter without fooling yourself.",
            "Train a binary classifier on MNIST and measure it with cross-validation, a confusion matrix, precision, recall, F1, PR and ROC curves.",
            "Go beyond binary: multiclass (OvR, OvO), error analysis, multilabel and multioutput classification.",
        ], rel),
        md("""
> 📖 This notebook follows the code of **Géron, 2nd edition**: the sections of **Chapter 1** we covered in class, then all of **Chapter 3**.
>
> ▶️ Every cell is complete. Run them in order with **Shift + Enter** and read the text in between. Part 2 trains several models on 60,000 images: some cells take a minute or two. The whole notebook takes about 15–20 minutes to run on Colab."""),
        code(SETUP),

        md("# Part 1: The Machine Learning landscape (Chapter 1)"),
        # ------------------------------------------------------------ 1
        md("""
## 1. Does money make people happier? Load the book's data
The book joins two tables: the OECD's **Better Life Index** (life satisfaction) and the IMF's **GDP per capita**. The function below is the book's `prepare_country_stats()`: it joins the tables and sorts the countries by GDP. As in the book, we then keep 29 of the 36 countries for training. (The 7 left out come back later.)"""),
        code('''import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/lifesat/"
oecd_bli = pd.read_csv(DATA + "oecd_bli_2015.csv", thousands=",")
gdp_per_capita = pd.read_csv(DATA + "gdp_per_capita.csv", thousands=",", delimiter="\\t",
                             encoding="latin1", na_values="n/a")

def prepare_country_stats(oecd_bli, gdp_per_capita):
    oecd_bli = oecd_bli[oecd_bli["INEQUALITY"] == "TOT"]
    oecd_bli = oecd_bli.pivot(index="Country", columns="Indicator", values="Value")
    gdp_per_capita = gdp_per_capita.rename(columns={"2015": "GDP per capita"})
    gdp_per_capita = gdp_per_capita.set_index("Country")
    full_country_stats = pd.merge(left=oecd_bli, right=gdp_per_capita,
                                  left_index=True, right_index=True)
    full_country_stats = full_country_stats.sort_values(by="GDP per capita")
    return full_country_stats[["GDP per capita", "Life satisfaction"]]

full_country_stats = prepare_country_stats(oecd_bli, gdp_per_capita)
remove_indices = [0, 1, 6, 8, 33, 34, 35]
keep_indices = list(set(range(36)) - set(remove_indices))
sample_data = full_country_stats.iloc[keep_indices]      # the 29 countries used for training
missing_data = full_country_stats.iloc[remove_indices]   # the 7 left out
print(len(sample_data), "countries for training,", len(missing_data), "left out")'''),
        md("Table 1-1 of the book: five of the countries. Do you see a trend?"),
        code('''sample_data.loc[["Hungary", "Korea", "France", "Australia", "United States"]]'''),
        code('''sample_data.plot(kind="scatter", x="GDP per capita", y="Life satisfaction", figsize=(5, 3))
plt.axis([0, 60000, 0, 10])
plt.xlabel("GDP per capita (USD)")
plt.show()'''),

        # ------------------------------------------------------------ 2
        md("""
## 2. Model-based learning: a linear model
We **select a model**: life satisfaction as a linear function of GDP per capita, with two **parameters** θ₀ and θ₁:

$$\\text{life satisfaction} = \\theta_0 + \\theta_1 \\times \\text{GDP per capita}$$

Each choice of θ₀ and θ₁ gives a different line (the book's Figure 1-18):"""),
        code('''X = np.linspace(0, 60000, 1000)
sample_data.plot(kind="scatter", x="GDP per capita", y="Life satisfaction", figsize=(5, 3))
plt.plot(X, 2 * X / 100000, "r", label="θ0 = 0, θ1 = 2 × 10⁻⁵")
plt.plot(X, 8 - 5 * X / 100000, "g", label="θ0 = 8, θ1 = -5 × 10⁻⁵")
plt.plot(X, 4 + 5 * X / 100000, "b", label="θ0 = 4, θ1 = 5 × 10⁻⁵")
plt.axis([0, 60000, 0, 10])
plt.legend(fontsize=9)
plt.show()'''),
        md("""
**Training** = letting an algorithm find the parameter values that minimise a **cost function** (for linear regression, the distance between the line and the training examples). This is Code Example 1-1:"""),
        code('''import sklearn.linear_model

X = np.c_[sample_data["GDP per capita"]]
y = np.c_[sample_data["Life satisfaction"]]

# Select a linear model
model = sklearn.linear_model.LinearRegression()

# Train the model
model.fit(X, y)

t0, t1 = model.intercept_[0], model.coef_[0][0]
print(f"θ0 = {t0:.2f}, θ1 = {t1:.2e}")      # the book: θ0 = 4.85, θ1 = 4.91e-05

# Make a prediction for Cyprus
X_new = [[22587]]  # Cyprus's GDP per capita
print(model.predict(X_new))  # outputs [[5.96242338]]'''),
        code('''Xs = np.linspace(0, 60000, 1000)
sample_data.plot(kind="scatter", x="GDP per capita", y="Life satisfaction", figsize=(5, 3))
plt.plot(Xs, t0 + t1 * Xs, "b")
plt.plot([22587, 22587], [0, model.predict(X_new)[0, 0]], "r--")
plt.plot(22587, model.predict(X_new)[0, 0], "ro")
plt.text(25000, 5.0, "Prediction for Cyprus = 5.96", color="b")
plt.axis([0, 60000, 0, 10])
plt.show()'''),
        md("""
**Vocabulary**
* Each country is an **instance**. GDP per capita is the **feature** (in `X`). Life satisfaction is the **label** (in `y`).
* Labels are known for every training example: **supervised learning**. The label is a number: **regression**.
* Using the trained model on a new case (Cyprus) is called **inference**."""),

        # ------------------------------------------------------------ 3
        md("""
## 3. Instance-based learning: k-nearest neighbours
An instance-based learner doesn't build a formula. It remembers the examples and compares a new case with the most similar ones. Which countries have a GDP closest to Cyprus's $22,587?"""),
        code('''distances = (sample_data["GDP per capita"] - 22587).abs()
sample_data.assign(distance=distances).sort_values("distance").head(3)'''),
        md("Slovenia (5.7), Spain (6.5) and Portugal (5.1) average to **5.77**. The book swaps the model by changing two lines:"),
        code('''import sklearn.neighbors

model = sklearn.neighbors.KNeighborsRegressor(n_neighbors=3)
model.fit(X, y)
print(model.predict(X_new))  # [[5.76666667]]'''),
        md("`n_neighbors=3` is a **hyperparameter**: a setting of the learning algorithm that you choose before training. **Parameters** (θ₀, θ₁) are learned; hyperparameters are chosen."),

        # ------------------------------------------------------------ 4
        md("""
## 4. Overfitting the training data
Now use **all 36 countries** and a very flexible model: a polynomial of degree 30 (the book's Figure 1-22). It passes close to the training points, but would you trust its predictions?"""),
        code('''from sklearn import preprocessing, pipeline

Xfull = np.c_[full_country_stats["GDP per capita"]]
yfull = np.c_[full_country_stats["Life satisfaction"]]

poly = preprocessing.PolynomialFeatures(degree=30, include_bias=False)
scaler = preprocessing.StandardScaler()
lin_reg2 = sklearn.linear_model.LinearRegression()
pipeline_reg = pipeline.Pipeline([("poly", poly), ("scal", scaler), ("lin", lin_reg2)])
pipeline_reg.fit(Xfull, yfull)

Xs = np.linspace(0, 110000, 1000)
full_country_stats.plot(kind="scatter", x="GDP per capita", y="Life satisfaction", figsize=(8, 3))
plt.plot(Xs, pipeline_reg.predict(Xs[:, np.newaxis]))
plt.axis([0, 110000, 0, 10])
plt.xlabel("GDP per capita (USD)")
plt.show()'''),
        md("""
A complex model can also find patterns in pure noise. The book's example: every country with a **w** in its name has a life satisfaction above 7. A chance pattern, but a complex model can't tell it from a real one."""),
        code('''full_country_stats.loc[[c for c in full_country_stats.index if "W" in c.upper()]]["Life satisfaction"]'''),
        md("""
**Cures for overfitting:** a simpler model (fewer parameters, fewer attributes, or constraints), more training data, less noise in the data.

## 5. Regularisation
Constraining a model to make it simpler is **regularisation**. The book's Figure 1-23 compares three lines:
* dotted: linear model on the 29 training countries (circles),
* dashed: linear model on all 36 countries (circles and squares),
* solid: the first model with a regularisation constraint (Ridge, `alpha=10**9.5`) that keeps the slope small.

The regularised model fits the circles a little worse, but the squares, which it never saw, better."""),
        code('''Xsample = np.c_[sample_data["GDP per capita"]]
ysample = np.c_[sample_data["Life satisfaction"]]
lin_reg_full = sklearn.linear_model.LinearRegression().fit(Xfull, yfull)
ridge = sklearn.linear_model.Ridge(alpha=10**9.5).fit(Xsample, ysample)

Xs = np.linspace(0, 110000, 1000)
plt.figure(figsize=(8, 3))
plt.plot(sample_data["GDP per capita"], sample_data["Life satisfaction"], "bo")
plt.plot(missing_data["GDP per capita"], missing_data["Life satisfaction"], "rs")
plt.plot(Xs, t0 + t1 * Xs, "b:", label="Linear model on partial data")
plt.plot(Xs, lin_reg_full.intercept_[0] + lin_reg_full.coef_[0][0] * Xs, "r--", label="Linear model on all data")
plt.plot(Xs, np.ravel(ridge.intercept_)[0] + np.ravel(ridge.coef_)[0] * Xs, "b", label="Regularized linear model on partial data")
plt.legend(loc="lower right")
plt.axis([0, 110000, 0, 10])
plt.xlabel("GDP per capita (USD)")
plt.show()'''),
        md("""
`alpha` is a **hyperparameter**: it is set before training and stays fixed during training. A very large `alpha` gives an almost flat line: no overfitting, but probably no good solution either.

## 6. Underfitting the training data
The opposite problem: the model is **too simple** to learn the structure of the data. A straight line through all 36 countries misses even the training data, because reality is more complex than a line. Compare the training errors (RMSE, in life-satisfaction points):"""),
        code('''from sklearn.metrics import mean_squared_error

def train_rmse(degree):
    m = pipeline.Pipeline([("poly", preprocessing.PolynomialFeatures(degree, include_bias=False)),
                           ("scal", preprocessing.StandardScaler()),
                           ("lin", sklearn.linear_model.LinearRegression())]).fit(Xfull, yfull)
    return np.sqrt(mean_squared_error(yfull, m.predict(Xfull)))

for degree in [1, 2, 3, 30]:
    print(f"degree {degree:2d}: training RMSE = {train_rmse(degree):.2f}")'''),
        md("""
The training error keeps falling as the model gets more complex. That alone can't tell us which model is best: degree 30 has the lowest training error and is clearly overfitting. **Cures for underfitting:** a more powerful model, better features, fewer constraints (less regularisation).

## 7. Testing and validating
The only way to know how well a model generalises is to try it on new cases. Split the data into a **training set** and a **test set** (commonly 80% / 20%). The error on the test set estimates the **generalisation error**."""),
        code('''from sklearn.model_selection import train_test_split

X_tv, X_test_c, y_tv, y_test_c = train_test_split(Xfull, yfull, test_size=0.2, random_state=42)
print(len(X_tv), "countries for training and validation,", len(X_test_c), "for the test set")'''),
        md("""
## 8. Hyperparameter tuning and model selection
Which polynomial degree should we use? If we tried every degree on the **test set** and kept the best, we would be fitting our choice to that test set, and the test error would be too optimistic.

**Holdout validation**: hold out part of the training set as a **validation set**, train the candidates on the rest, pick the best on the validation set, retrain it on the full training set, and only then measure it **once** on the test set."""),
        code('''def poly_model(degree):
    return pipeline.Pipeline([("poly", preprocessing.PolynomialFeatures(degree, include_bias=False)),
                              ("scal", preprocessing.StandardScaler()),
                              ("lin", sklearn.linear_model.LinearRegression())])

X_train_c, X_valid_c, y_train_c, y_valid_c = train_test_split(X_tv, y_tv, test_size=0.25, random_state=42)

for degree in [1, 2, 3, 4, 6]:
    m = poly_model(degree).fit(X_train_c, y_train_c)
    rmse_valid = np.sqrt(mean_squared_error(y_valid_c, m.predict(X_valid_c)))
    print(f"degree {degree}: validation RMSE = {rmse_valid:.2f}")'''),
        code('''best_degree = min([1, 2, 3, 4, 6], key=lambda d: mean_squared_error(
    y_valid_c, poly_model(d).fit(X_train_c, y_train_c).predict(X_valid_c)))
final_model = poly_model(best_degree).fit(X_tv, y_tv)          # retrain on the full training set
test_rmse = np.sqrt(mean_squared_error(y_test_c, final_model.predict(X_test_c)))
print("best degree on the validation set:", best_degree)
print(f"test RMSE, measured once: {test_rmse:.2f}")'''),
        md("""
With only 36 countries these numbers are noisy: a validation set of 7 countries is small. **Cross-validation** uses many small validation sets and averages the results. We use it on the digits below.

---
# Part 2: Classification (Chapter 3)

## 9. MNIST
70,000 small images of handwritten digits, each labelled with the digit it shows. Downloading takes about a minute the first time."""),
        code('''from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", version=1, as_frame=False)
mnist.keys()'''),
        code('''X, y = mnist["data"], mnist["target"]
print(X.shape)   # (70000, 784): 70,000 images, 784 features each
print(y.shape)'''),
        md("Each image is 28 × 28 = 784 pixels, from 0 (white) to 255 (black). Reshape one feature vector to 28 × 28 to see it:"),
        code('''some_digit = X[0]
some_digit_image = some_digit.reshape(28, 28)
plt.imshow(some_digit_image, cmap="binary")
plt.axis("off")
plt.show()
print("label:", y[0])'''),
        md("The label is a string. Most ML algorithms expect numbers, so cast `y` to integers:"),
        code('''y = y.astype(np.uint8)

def plot_digits(instances, images_per_row=10):
    size = 28
    images_per_row = min(len(instances), images_per_row)
    n_rows = (len(instances) - 1) // images_per_row + 1
    n_empty = n_rows * images_per_row - len(instances)
    padded = np.concatenate([instances, np.zeros((n_empty, size * size))], axis=0)
    grid = padded.reshape((n_rows, images_per_row, size, size))
    big_image = grid.transpose(0, 2, 1, 3).reshape(n_rows * size, images_per_row * size)
    plt.imshow(big_image, cmap="binary")
    plt.axis("off")

plt.figure(figsize=(7, 7))
plot_digits(X[:100])     # Figure 3-1
plt.show()'''),
        md("Always set the test set aside before looking closely at the data. MNIST is already split: the first 60,000 images for training, the last 10,000 for testing. The training set is already shuffled."),
        code('''X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]'''),

        # ------------------------------------------------------------ 10
        md("""
## 10. Training a binary classifier: the 5-detector
Simplify first: two classes, **5** and **not 5**."""),
        code('''y_train_5 = (y_train == 5)   # True for all 5s, False for all other digits
y_test_5 = (y_test == 5)

from sklearn.linear_model import SGDClassifier

sgd_clf = SGDClassifier(random_state=42)
sgd_clf.fit(X_train, y_train_5)
sgd_clf.predict([some_digit])'''),

        # ------------------------------------------------------------ 11
        md("""
## 11. Measuring accuracy with cross-validation
3-fold cross-validation: split the training set into 3 folds, train on 2, evaluate on the third, three times."""),
        code('''from sklearn.model_selection import cross_val_score

cross_val_score(sgd_clf, X_train, y_train_5, cv=3, scoring="accuracy")'''),
        md("The same thing by hand, for more control (the book's sidebar). `StratifiedKFold` keeps the share of 5s the same in every fold:"),
        code('''from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone

skfolds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
for train_index, test_index in skfolds.split(X_train, y_train_5):
    clone_clf = clone(sgd_clf)
    clone_clf.fit(X_train[train_index], y_train_5[train_index])
    y_pred = clone_clf.predict(X_train[test_index])
    n_correct = sum(y_pred == y_train_5[test_index])
    print(n_correct / len(y_pred))'''),
        md("Above 93%. Impressive? Here is a classifier that never predicts 5:"),
        code('''from sklearn.base import BaseEstimator

class Never5Classifier(BaseEstimator):
    def fit(self, X, y=None):
        return self
    def predict(self, X):
        return np.zeros((len(X), 1), dtype=bool)

never_5_clf = Never5Classifier()
cross_val_score(never_5_clf, X_train, y_train_5, cv=3, scoring="accuracy")'''),
        md("Over 90%: only about 10% of the images are 5s. On **skewed datasets** accuracy is a poor measure."),

        # ------------------------------------------------------------ 12
        md("""
## 12. The confusion matrix
Count how often each actual class is predicted as each class. `cross_val_predict` gives a clean prediction for every training image, made by a model that never saw it:"""),
        code('''from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix

y_train_pred = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3)
confusion_matrix(y_train_5, y_train_pred)'''),
        md("""
Rows are **actual** classes, columns **predicted** classes:

|  | predicted not 5 | predicted 5 |
|---|---|---|
| **actual not 5** | true negatives (TN) | false positives (FP) |
| **actual 5** | false negatives (FN) | true positives (TP) |

A perfect classifier has non-zero values only on the diagonal:"""),
        code('''y_train_perfect_predictions = y_train_5   # pretend we reached perfection
confusion_matrix(y_train_5, y_train_perfect_predictions)'''),

        # ------------------------------------------------------------ 13
        md("""
## 13. Precision, recall and F1
* **Precision** = TP / (TP + FP): when the detector says "5", how often is it right?
* **Recall** (sensitivity, true positive rate) = TP / (TP + FN): of all real 5s, how many does it find?
* **F1** = the harmonic mean of the two: high only when both are high."""),
        code('''from sklearn.metrics import precision_score, recall_score, f1_score

print("precision:", precision_score(y_train_5, y_train_pred))
print("recall:   ", recall_score(y_train_5, y_train_pred))
print("F1:       ", f1_score(y_train_5, y_train_pred))'''),

        # ------------------------------------------------------------ 14
        md("""
## 14. The precision/recall trade-off
The classifier computes a **score** for each image and compares it with a **threshold** (0 by default). `decision_function()` returns the score, so we can choose any threshold:"""),
        code('''y_scores = sgd_clf.decision_function([some_digit])
print(y_scores)
threshold = 0
print("threshold 0:   ", y_scores > threshold)
threshold = 8000
print("threshold 8000:", y_scores > threshold)   # raising the threshold lowers recall'''),
        md("Get the scores of all training images with cross-validation, then precision and recall for every possible threshold (Figure 3-4):"),
        code('''y_scores = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3, method="decision_function")

from sklearn.metrics import precision_recall_curve
precisions, recalls, thresholds = precision_recall_curve(y_train_5, y_scores)

recall_90_precision = recalls[np.argmax(precisions >= 0.90)]
threshold_90_precision = thresholds[np.argmax(precisions >= 0.90)]

plt.figure(figsize=(8, 4))
plt.plot(thresholds, precisions[:-1], "b--", label="Precision", linewidth=2)
plt.plot(thresholds, recalls[:-1], "g-", label="Recall", linewidth=2)
plt.axvline(threshold_90_precision, color="r", linestyle=":")
plt.legend(loc="center right")
plt.xlabel("Threshold")
plt.grid(True)
plt.axis([-50000, 50000, 0, 1])
plt.show()'''),
        md("Or plot precision directly against recall (Figure 3-5). Precision falls sharply around 80% recall:"),
        code('''plt.figure(figsize=(6, 5))
plt.plot(recalls, precisions, "b-", linewidth=2)
plt.plot([recall_90_precision], [0.9], "ro")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.axis([0, 1, 0, 1])
plt.grid(True)
plt.show()'''),
        md("Aim for 90% precision: find the lowest threshold that gives at least 90%."),
        code('''print("threshold for 90% precision:", threshold_90_precision)
y_train_pred_90 = (y_scores >= threshold_90_precision)
print("precision:", precision_score(y_train_5, y_train_pred_90))
print("recall:   ", recall_score(y_train_5, y_train_pred_90))'''),
        md("A 90%-precision classifier, but with a much lower recall. If someone says \"let's reach 99% precision\", ask: **at what recall?**"),

        # ------------------------------------------------------------ 15
        md("""
## 15. The ROC curve
The ROC curve plots the true positive rate (recall) against the **false positive rate** (FPR, the share of non-5s wrongly called 5; FPR = 1 − specificity)."""),
        code('''from sklearn.metrics import roc_curve, roc_auc_score

fpr, tpr, thresholds = roc_curve(y_train_5, y_scores)

def plot_roc_curve(fpr, tpr, label=None):
    plt.plot(fpr, tpr, linewidth=2, label=label)
    plt.plot([0, 1], [0, 1], "k--")     # a purely random classifier
    plt.xlabel("False positive rate (1 - specificity)")
    plt.ylabel("True positive rate (recall)")
    plt.grid(True)

plt.figure(figsize=(6, 5))
plot_roc_curve(fpr, tpr)
plt.show()
print("ROC AUC:", roc_auc_score(y_train_5, y_scores))'''),
        md("Compare with a `RandomForestClassifier`. It has no `decision_function()`, so use the probability of the positive class from `predict_proba()` as the score (this cell takes a few minutes):"),
        code('''from sklearn.ensemble import RandomForestClassifier

forest_clf = RandomForestClassifier(random_state=42)
y_probas_forest = cross_val_predict(forest_clf, X_train, y_train_5, cv=3, method="predict_proba")
y_scores_forest = y_probas_forest[:, 1]   # score = probability of the positive class
fpr_forest, tpr_forest, thresholds_forest = roc_curve(y_train_5, y_scores_forest)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, "b:", linewidth=2, label="SGD")
plot_roc_curve(fpr_forest, tpr_forest, "Random Forest")
plt.legend(loc="lower right")
plt.show()

print("ROC AUC, Random Forest:", roc_auc_score(y_train_5, y_scores_forest))
y_train_pred_forest = y_scores_forest > 0.5
print("precision:", precision_score(y_train_5, y_train_pred_forest))
print("recall:   ", recall_score(y_train_5, y_train_pred_forest))'''),
        md("Rule of thumb: prefer the **PR curve** when the positive class is rare or when false positives matter more than false negatives; otherwise the **ROC curve**."),

        # ------------------------------------------------------------ 16
        md("""
## 16. Multiclass classification
Some algorithms handle many classes natively (SGD, Random Forest); others are strictly binary (Logistic Regression, SVM). Two strategies turn binary classifiers into a multiclass one:
* **One-versus-the-rest (OvR):** 10 detectors, pick the highest score.
* **One-versus-one (OvO):** one classifier per pair of digits, N × (N − 1) / 2 = 45, pick the digit that wins the most duels.

Scikit-Learn chooses automatically. `SVC` uses OvO.

> ⏱ An SVC on all 60,000 images takes a long time on Colab, so we train it on the first 2,000 images. Set `FAST = False` to use the book's full sizes everywhere below (much slower)."""),
        code('''FAST = True
N_SVC = 2000 if FAST else 60000      # images for the SVC models
N_CV = 20000 if FAST else 60000      # images for the multiclass cross-validation
N_KNN_CV = 6000 if FAST else 60000   # images for the multilabel cross-validation

from sklearn.svm import SVC

svm_clf = SVC(gamma="auto", random_state=42)
svm_clf.fit(X_train[:N_SVC], y_train[:N_SVC])   # y_train, not y_train_5
svm_clf.predict([some_digit])'''),
        code('''some_digit_scores = svm_clf.decision_function([some_digit])
print(some_digit_scores.round(2))   # one score per class
print("highest score:", np.argmax(some_digit_scores), "| classes:", svm_clf.classes_)'''),
        md("Force OvR with `OneVsRestClassifier`:"),
        code('''from sklearn.multiclass import OneVsRestClassifier

ovr_clf = OneVsRestClassifier(SVC(gamma="auto", random_state=42))
ovr_clf.fit(X_train[:N_SVC], y_train[:N_SVC])
print(ovr_clf.predict([some_digit]), "|", len(ovr_clf.estimators_), "binary classifiers")'''),
        md("`SGDClassifier` handles the 10 classes directly, one score per class (this takes a minute or two):"),
        code('''sgd_clf.fit(X_train, y_train)
print(sgd_clf.predict([some_digit]))
sgd_clf.decision_function([some_digit]).round()'''),
        code('''cross_val_score(sgd_clf, X_train[:N_CV], y_train[:N_CV], cv=3, scoring="accuracy")'''),
        md("With recent versions of scikit-learn, this model may predict **3** for our first image, a 5: the scores for 3 and 5 are close (the book's run had a slight doubt about 3). Accuracy is still above 84%. Scaling the inputs (Chapter 2) improves it:"),
        code('''from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train.astype(np.float64))
cross_val_score(sgd_clf, X_train_scaled[:N_CV], y_train[:N_CV], cv=3, scoring="accuracy")'''),

        # ------------------------------------------------------------ 17
        md("""
## 17. Error analysis
Look at the confusion matrix of the 10-class model, first as an image:"""),
        code('''y_train_pred = cross_val_predict(sgd_clf, X_train_scaled[:N_CV], y_train[:N_CV], cv=3)
conf_mx = confusion_matrix(y_train[:N_CV], y_train_pred)
print(conf_mx)
plt.matshow(conf_mx, cmap=plt.cm.gray)
plt.show()'''),
        md("Focus on the errors: divide each row by the number of images of that class, and fill the diagonal with zeros. Bright cells are frequent mistakes. Rows are actual classes, columns predicted."),
        code('''row_sums = conf_mx.sum(axis=1, keepdims=True)
norm_conf_mx = conf_mx / row_sums
np.fill_diagonal(norm_conf_mx, 0)
plt.matshow(norm_conf_mx, cmap=plt.cm.gray)
plt.show()'''),
        md("The column for 8 is bright: many digits are misread as 8. 3s and 5s are confused in both directions. Look at some of them: on the left, images classified as 3; on the right, as 5."),
        code('''X_cv, y_cv = X_train[:N_CV], y_train[:N_CV]
cl_a, cl_b = 3, 5
X_aa = X_cv[(y_cv == cl_a) & (y_train_pred == cl_a)]
X_ab = X_cv[(y_cv == cl_a) & (y_train_pred == cl_b)]
X_ba = X_cv[(y_cv == cl_b) & (y_train_pred == cl_a)]
X_bb = X_cv[(y_cv == cl_b) & (y_train_pred == cl_b)]

plt.figure(figsize=(8, 8))
plt.subplot(221); plot_digits(X_aa[:25], images_per_row=5); plt.title("3 read as 3")
plt.subplot(222); plot_digits(X_ab[:25], images_per_row=5); plt.title("3 read as 5")
plt.subplot(223); plot_digits(X_ba[:25], images_per_row=5); plt.title("5 read as 3")
plt.subplot(224); plot_digits(X_bb[:25], images_per_row=5); plt.title("5 read as 5")
plt.show()'''),
        md("SGD is a linear model: it gives each pixel a weight per class and sums. 3s and 5s differ by a few pixels, so small shifts or rotations confuse it. Centring and straightening the images would help."),

        # ------------------------------------------------------------ 18
        md("""
## 18. Multilabel classification
Several yes/no labels per image. The book's example: is the digit **large** (7, 8 or 9) and is it **odd**?"""),
        code('''from sklearn.neighbors import KNeighborsClassifier

y_train_large = (y_train >= 7)
y_train_odd = (y_train % 2 == 1)
y_multilabel = np.c_[y_train_large, y_train_odd]

knn_clf = KNeighborsClassifier()
knn_clf.fit(X_train, y_multilabel)
knn_clf.predict([some_digit])   # a 5: not large, odd'''),
        md("Evaluate with the F1 score of each label, averaged (k-NN predictions are slow, so this uses a subset):"),
        code('''y_train_knn_pred = cross_val_predict(knn_clf, X_train[:N_KNN_CV], y_multilabel[:N_KNN_CV], cv=3)
f1_score(y_multilabel[:N_KNN_CV], y_train_knn_pred, average="macro")'''),

        # ------------------------------------------------------------ 19
        md("""
## 19. Multioutput classification
Each label can have many values. The book's example removes noise from images: the input is a noisy digit, the output is a clean one, **one label per pixel** (784 labels, each from 0 to 255)."""),
        code('''noise = np.random.randint(0, 100, (len(X_train), 784))
X_train_mod = X_train + noise
noise = np.random.randint(0, 100, (len(X_test), 784))
X_test_mod = X_test + noise
y_train_mod = X_train
y_test_mod = X_test

knn_clf.fit(X_train_mod, y_train_mod)
some_index = 0
clean_digit = knn_clf.predict([X_test_mod[some_index]])

plt.figure(figsize=(9, 3))
for i, (img, title) in enumerate([(X_test_mod[some_index], "noisy input"),
                                  (clean_digit[0], "cleaned by the model"),
                                  (y_test_mod[some_index], "original")]):
    plt.subplot(1, 3, i + 1)
    plt.imshow(img.reshape(28, 28), cmap="binary")
    plt.title(title)
    plt.axis("off")
plt.show()'''),
        md("""
## ✅ What you did
* Part 1: model-based and instance-based learning, overfitting, underfitting, regularisation, and holdout validation for choosing a hyperparameter.
* Part 2: a binary classifier, cross-validation, the confusion matrix, precision, recall, F1, the precision/recall trade-off, PR and ROC curves, multiclass (OvR, OvO), error analysis, multilabel and multioutput classification.

**Optional, from the book's exercises:** reach over 97% test accuracy on MNIST with `KNeighborsClassifier` (try a grid search on `weights` and `n_neighbors`), or grow the training set by shifting each image one pixel in each direction (data augmentation)."""),
        md(FOOTER),
    ]
    save(cells, rel)
