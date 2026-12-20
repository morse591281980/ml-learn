"""Session 01 notebook: Géron (2nd edition), Chapter 1 (selected sections) and Chapter 3.

Follows the code of the book's Chapters 1 and 3 (ageron/handson-ml2), with examples
chosen for the course:
  * Part 1: predicting used-car prices (data/used_cars.csv, simulated for teaching).
  * Part 2: breast tumour diagnosis (Breast Cancer Wisconsin) and wine cultivars (Wine),
    two real datasets that ship with scikit-learn.
Built by tools/build_notebooks.py.
"""
from build_notebooks import FOOTER, OWNER, REPO, SETUP, code, header, md, save


def session01():
    rel = "notebooks/01_landscape_and_classification.ipynb"
    cars_url = f"https://raw.githubusercontent.com/{OWNER}/{REPO}/main/data/used_cars.csv"
    cells = [
        header("01", "The Machine Learning landscape and classification", "Chapters 1 and 3", "90 min", [
            "Train a model-based learner (linear regression) and an instance-based one (k-nearest neighbours) to predict car prices.",
            "Explain parameters, hyperparameters, the cost function (RMSE), underfitting, overfitting and regularisation.",
            "Use a validation set to choose a hyperparameter, and a test set to estimate the generalisation error.",
            "Train a binary classifier and measure it: cross-validation, confusion matrix, precision, recall, F1, PR and ROC curves.",
            "Go beyond two classes: OvR and OvO, error analysis, the effect of scaling, multilabel classification.",
        ], rel),
        md("""
> 📖 This notebook follows the code of **Géron, 2nd edition, Chapters 1 and 3**, with the examples from the slides:
> * **Part 1:** predicting the price of a used car. The data (1,000 cars) is **simulated** for teaching: realistic, but not from real adverts.
> * **Part 2:** two **real** datasets that come with scikit-learn: breast tumour biopsies (malignant or benign) and the chemical analysis of wines from three grape cultivars.
>
> ▶️ Every cell is complete. Run them in order with **Shift + Enter** and read the text in between. The whole notebook runs in about a minute."""),
        code(SETUP),

        md("# Part 1: The Machine Learning landscape (Chapter 1)"),
        md("""
## 1. The data: used cars
Each row is one car: its **features** (brand, model year, kilometres, fuel, gearbox) and its **label**, the price it sold for."""),
        code(f'''cars = pd.read_csv("{cars_url}")
cars.head()'''),
        code('''cars.describe()'''),
        md("""
## 2. Supervised learning with several features
To feed a model, every feature must be a number. As on the slides: `age = 2025 - model_year`, `premium = 1` for BMW and Mercedes-Benz, `automatic = 1` for an automatic gearbox."""),
        code('''cars["age"] = 2025 - cars["model_year"]
cars["premium"] = cars["brand"].isin(["BMW", "Mercedes-Benz"]).astype(int)
cars["automatic"] = (cars["gearbox"] == "automatic").astype(int)

features = ["km", "age", "premium", "automatic"]
X = cars[features].values          # features
y = cars["price_eur"].values       # labels
X[:3], y[:3]'''),
        md("""
The model: $\\text{price} = \\theta_0 + \\theta_1 \\cdot \\text{km} + \\theta_2 \\cdot \\text{age} + \\theta_3 \\cdot \\text{premium} + \\theta_4 \\cdot \\text{automatic}$

**Training** finds the θ values that make predictions closest to the real prices."""),
        code('''from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X, y)

print("θ0 =", round(model.intercept_))
for name, theta in zip(features, model.coef_):
    print(f"θ for {name:9s} = {theta:,.3f}")'''),
        md("Predict the price of a car that is not in the data (**inference**). Step by step, the prediction is θ₀ plus each θ times its feature:"),
        code('''new_car = [[90_000, 6, 0, 1]]    # 90,000 km, 6 years old, not premium, automatic
print("prediction:", model.predict(new_car))

by_hand = model.intercept_ + sum(t * v for t, v in zip(model.coef_, new_car[0]))
print("by hand:   ", by_hand)'''),

        md("""
## 3. Model-based learning: one feature, a straight line
As on the slides, take only the Toyotas and one feature, the kilometres: $\\text{price} = \\theta_0 + \\theta_1 \\times \\text{km}$."""),
        code('''toyota = cars[(cars["brand"] == "Toyota") & (cars["km"] <= 260_000)].sample(32, random_state=5).sort_values("km")
X_km = toyota[["km"]].values
y_km = toyota["price_eur"].values

lin_reg = LinearRegression().fit(X_km, y_km)
t0, t1 = lin_reg.intercept_, lin_reg.coef_[0]
print(f"θ0 = {t0:,.0f} €,  θ1 = {t1:.4f} € per km")

km_grid = np.linspace(0, 260_000, 500)
plt.scatter(X_km, y_km)
plt.plot(km_grid, t0 + t1 * km_grid, "r-")
plt.xlabel("kilometres"); plt.ylabel("price (€)")
plt.show()'''),
        md("""
**The cost function, RMSE**, step by step, as on the slide:
1. error for each car = actual − predicted
2. square each error
3. average the squares (mean squared error, MSE)
4. take the square root: back in euros"""),
        code('''predicted = lin_reg.predict(X_km)
errors = y_km - predicted            # 1. errors
squared = errors ** 2                # 2. squares
mse = squared.mean()                 # 3. average
rmse = np.sqrt(mse)                  # 4. square root
print(f"MSE = {mse:,.0f} €²,  RMSE = {rmse:,.0f} €")

from sklearn.metrics import mean_squared_error
print("scikit-learn agrees:", np.sqrt(mean_squared_error(y_km, predicted)))'''),

        md("""
## 4. Instance-based learning: k-nearest neighbours
No formula with parameters: find the k cars with the closest kilometres and average their prices. The book swaps the model by changing two lines."""),
        code('''from sklearn.neighbors import KNeighborsRegressor

knn = KNeighborsRegressor(n_neighbors=3)
knn.fit(X_km, y_km)
print("k-NN prediction for 90,000 km:", knn.predict([[90_000]]))

# by hand: the 3 closest cars and their average price
toyota.assign(distance=(toyota["km"] - 90_000).abs()).sort_values("distance").head(3)'''),
        md("`n_neighbors=3` is a **hyperparameter**: a setting of the learning algorithm, chosen before training. θ₀ and θ₁ are **parameters**: learned during training."),

        md("""
## 5. Underfitting and overfitting
A polynomial of degree d: $\\text{price} = \\theta_0 + \\theta_1 \\text{km} + \\theta_2 \\text{km}^2 + \\dots + \\theta_d \\text{km}^d$. More degrees, more parameters, more flexibility."""),
        code('''from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

def poly_model(degree):
    return make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler(), LinearRegression())

plt.scatter(X_km, y_km)
for degree, style in [(1, "g-"), (2, "b-"), (12, "r-")]:
    m = poly_model(degree).fit(X_km, y_km)
    plt.plot(km_grid, m.predict(km_grid.reshape(-1, 1)), style, label=f"degree {degree}")
plt.ylim(0, 30_000); plt.legend()
plt.xlabel("kilometres"); plt.ylabel("price (€)")
plt.show()'''),
        md("Training error alone can't tell them apart: it keeps falling as the degree rises. The error on cars the model did not see (here: leave-one-out cross-validation) shows underfitting on the left and overfitting on the right."),
        code('''from sklearn.model_selection import cross_val_score, LeaveOneOut
from sklearn.dummy import DummyRegressor

for degree in [0, 1, 2, 3, 6, 9]:
    m = DummyRegressor() if degree == 0 else poly_model(degree)    # degree 0: always the average price
    train_rmse = np.sqrt(mean_squared_error(y_km, m.fit(X_km, y_km).predict(X_km)))
    loo_rmse = np.sqrt(-cross_val_score(m, X_km, y_km, cv=LeaveOneOut(), scoring="neg_mean_squared_error").mean())
    print(f"degree {degree}: training RMSE {train_rmse:7,.0f} €   left-out RMSE {loo_rmse:9,.0f} €")'''),
        md("""
## 6. Regularisation
Train only on cars under 130,000 km, then look at the high-km cars it never saw. Ridge regression adds a penalty to the cost: $\\text{cost} = \\text{MSE} + \\alpha\\,\\theta_1^2$. A larger α keeps the slope smaller."""),
        code('''from sklearn.linear_model import Ridge

low = toyota["km"].values < 130_000
X_low, y_low = X_km[low], y_km[low]
X_high, y_high = X_km[~low], y_km[~low]

plt.scatter(X_low, y_low, label="training cars (< 130,000 km)")
plt.scatter(X_high, y_high, marker="s", label="never seen")
for alpha, style in [(0, "b:"), (10**11, "b-")]:
    m = Ridge(alpha=alpha).fit(X_low, y_low)
    err = np.sqrt(mean_squared_error(y_high, m.predict(X_high)))
    plt.plot(km_grid, m.predict(km_grid.reshape(-1, 1)), style, label=f"α = {alpha:.0e}: error on unseen {err:,.0f} €")
plt.ylim(0, 30_000); plt.legend(fontsize=9)
plt.xlabel("kilometres"); plt.ylabel("price (€)")
plt.show()'''),
        md("""
## 7. Testing and validating
Set a **test set** aside before anything else (here 20% of the 1,000 cars). Its error estimates the **generalisation error**."""),
        code('''from sklearn.model_selection import train_test_split

train_set, test_set = train_test_split(cars, test_size=0.2, random_state=42)
print(len(train_set), "training cars,", len(test_set), "test cars")'''),
        md("""
## 8. Hyperparameter tuning and model selection: holdout validation
Never choose a model or a hyperparameter with the test set. Hold out a **validation set** from the training data, compare the candidates there, retrain the winner on the whole training set, then measure it **once** on the test set.

The candidates: a linear model with only the kilometres, a linear model with all four features, and k-nearest neighbours with two values of the hyperparameter k."""),
        code('''from sklearn.neighbors import KNeighborsRegressor

candidates = {
    "linear, km only":     (LinearRegression(), ["km"]),
    "linear, 4 features":  (LinearRegression(), features),
    "k-NN, k = 3":         (make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3)), features),
    "k-NN, k = 15":        (make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15)), features),
}
tr, val = train_test_split(train_set, test_size=0.25, random_state=42)
scores = {}
for name, (m, cols) in candidates.items():
    m.fit(tr[cols], tr["price_eur"])
    scores[name] = np.sqrt(mean_squared_error(val["price_eur"], m.predict(val[cols])))
    print(f"{name:20s} validation RMSE = {scores[name]:,.0f} €")'''),
        code('''best = min(scores, key=scores.get)
m, cols = candidates[best]
m.fit(train_set[cols], train_set["price_eur"])                       # retrain on all training data
test_rmse = np.sqrt(mean_squared_error(test_set["price_eur"], m.predict(test_set[cols])))
print("winner:", best, f"| test RMSE, measured once: {test_rmse:,.0f} €")'''),

        md("""
---
# Part 2: Classification (Chapter 3)

## 9. The data: breast tumour biopsies
569 biopsies, 30 measurements of the cell nuclei each, and the diagnosis. We predict **malignant** (True) or **benign** (False): a **binary** classifier, like the book's 5-detector."""),
        code('''from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer()
X, y = cancer["data"], cancer["target"] == 0        # target 0 means malignant in this dataset
print(X.shape, "| malignant:", y.sum(), "of", len(y))
pd.DataFrame(X, columns=cancer["feature_names"]).iloc[:5, :6]'''),
        md("As in the book, set the test set aside first. `stratify=y` keeps the share of malignant cases the same in both sets."),
        code('''X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

malignant = y_train
plt.scatter(X_train[~malignant, 0], X_train[~malignant, 7], s=10, label="benign")
plt.scatter(X_train[malignant, 0], X_train[malignant, 7], s=10, label="malignant")
plt.xlabel("mean radius"); plt.ylabel("mean concave points"); plt.legend()
plt.show()'''),

        md("""
## 10. Training a binary classifier
The book's `SGDClassifier`. The measurements have very different scales, so we put a `StandardScaler` in front of it (more on scaling in section 17)."""),
        code('''from sklearn.linear_model import SGDClassifier

sgd_clf = make_pipeline(StandardScaler(), SGDClassifier(random_state=42))
sgd_clf.fit(X_train, y_train)
print("first patient, predicted malignant?", sgd_clf.predict(X_train[:1]), "| actual:", y_train[0])'''),

        md("""
## 11. Accuracy with cross-validation
$\\text{accuracy} = \\dfrac{\\text{correct predictions}}{\\text{all predictions}}$"""),
        code('''cross_val_score(sgd_clf, X_train, y_train, cv=3, scoring="accuracy")'''),
        md("Impressive? A \"classifier\" that always says benign:"),
        code('''from sklearn.base import BaseEstimator

class NeverMalignantClassifier(BaseEstimator):
    def fit(self, X, y=None):
        return self
    def predict(self, X):
        return np.zeros(len(X), dtype=bool)

cross_val_score(NeverMalignantClassifier(), X_train, y_train, cv=3, scoring="accuracy")'''),
        md("Over 60% accuracy while missing every cancer. On skewed data, accuracy can mislead."),

        md("""
## 12. The confusion matrix
Rows are the actual class, columns the predicted class."""),
        code('''from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix

y_train_pred = cross_val_predict(sgd_clf, X_train, y_train, cv=3)
cm = confusion_matrix(y_train, y_train_pred)
(tn, fp), (fn, tp) = cm
print(cm)
print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")'''),
        md("""
## 13. Precision, recall and F1, step by step
* $\\text{precision} = \\dfrac{TP}{TP + FP}$: when the model says malignant, how often is it right?
* $\\text{recall} = \\dfrac{TP}{TP + FN}$: of all malignant tumours, how many does it catch? (sensitivity)
* $F_1 = 2 \\times \\dfrac{\\text{precision} \\times \\text{recall}}{\\text{precision} + \\text{recall}}$"""),
        code('''precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
print(f"precision = {tp} / ({tp} + {fp}) = {precision:.3f}")
print(f"recall    = {tp} / ({tp} + {fn}) = {recall:.3f}")
print(f"F1        = {f1:.3f}")

from sklearn.metrics import precision_score, recall_score, f1_score
print("scikit-learn:", precision_score(y_train, y_train_pred), recall_score(y_train, y_train_pred), f1_score(y_train, y_train_pred))'''),

        md("""
## 14. The precision/recall trade-off
The classifier gives each patient a **score** and predicts malignant if score ≥ threshold (0 by default). `decision_function()` returns the scores, so we can pick any threshold."""),
        code('''y_scores = cross_val_predict(sgd_clf, X_train, y_train, cv=3, method="decision_function")

from sklearn.metrics import precision_recall_curve
precisions, recalls, thresholds = precision_recall_curve(y_train, y_scores)

plt.figure(figsize=(8, 4))
plt.plot(thresholds, precisions[:-1], "b--", label="precision")
plt.plot(thresholds, recalls[:-1], "g-", label="recall")
plt.xlabel("threshold"); plt.legend(); plt.grid(True)
plt.xlim(-100, 150)
plt.show()'''),
        md("For a cancer screen we want high recall: find the highest threshold that still catches at least 99% of malignant tumours, and see what it costs in precision."),
        code('''threshold_99_recall = thresholds[recalls[:-1] >= 0.99].max()
y_pred_99 = y_scores >= threshold_99_recall
print("threshold:", round(threshold_99_recall, 2))
print("recall:   ", recall_score(y_train, y_pred_99))
print("precision:", precision_score(y_train, y_pred_99))'''),
        code('''plt.plot(recalls, precisions, "b-")
plt.xlabel("recall"); plt.ylabel("precision"); plt.grid(True)
plt.show()'''),

        md("""
## 15. The ROC curve
$\\text{TPR} = \\dfrac{TP}{TP + FN}$ (recall) against $\\text{FPR} = \\dfrac{FP}{FP + TN}$ (1 − specificity), for every threshold."""),
        code('''from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

fpr, tpr, _ = roc_curve(y_train, y_scores)
forest_clf = RandomForestClassifier(random_state=42)
y_probas_forest = cross_val_predict(forest_clf, X_train, y_train, cv=3, method="predict_proba")
fpr_f, tpr_f, _ = roc_curve(y_train, y_probas_forest[:, 1])

plt.plot(fpr, tpr, label=f"SGD (AUC {roc_auc_score(y_train, y_scores):.3f})")
plt.plot(fpr_f, tpr_f, "--", label=f"Random Forest (AUC {roc_auc_score(y_train, y_probas_forest[:, 1]):.3f})")
plt.plot([0, 1], [0, 1], "k:")
plt.xlabel("false positive rate"); plt.ylabel("true positive rate (recall)"); plt.legend()
plt.show()'''),

        md("""
## 16. Multiclass classification: wine cultivars
178 wines, 13 chemical measurements, 3 grape cultivars.
* **One-versus-the-rest (OvR):** one detector per class, highest score wins: 3 classifiers.
* **One-versus-one (OvO):** one classifier per pair: N × (N − 1) / 2 = 3 × 2 / 2 = 3 (for 10 digits it would be 45)."""),
        code('''from sklearn.datasets import load_wine
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier

wine = load_wine()
Xw_train, Xw_test, yw_train, yw_test = train_test_split(wine["data"], wine["target"], test_size=0.2, stratify=wine["target"], random_state=42)

svm_clf = make_pipeline(StandardScaler(), SVC(decision_function_shape="ovo"))   # SVC uses OvO
svm_clf.fit(Xw_train, yw_train)
print("OvO duel scores for the first test wine:", svm_clf.decision_function(Xw_test[:1]).round(2))
print("prediction:", svm_clf.predict(Xw_test[:1]), "| actual:", yw_test[0])

ovr_clf = make_pipeline(StandardScaler(), OneVsRestClassifier(SVC()))
ovr_clf.fit(Xw_train, yw_train)
print("OvR scores:", ovr_clf.decision_function(Xw_test[:1]).round(2), "| detectors:", len(ovr_clf[-1].estimators_))'''),

        md("""
## 17. Error analysis, and the effect of scaling
The same `SGDClassifier` on raw and on scaled inputs. Scaling: $z = \\dfrac{x - \\text{mean}}{\\text{standard deviation}}$ for each feature."""),
        code('''sgd_raw = SGDClassifier(random_state=42)
sgd_scaled = make_pipeline(StandardScaler(), SGDClassifier(random_state=42))
for name, clf in [("raw", sgd_raw), ("scaled", sgd_scaled)]:
    print(name, cross_val_score(clf, Xw_train, yw_train, cv=3, scoring="accuracy").round(3))'''),
        code('''for name, clf in [("raw inputs", sgd_raw), ("scaled inputs", sgd_scaled)]:
    pred = cross_val_predict(clf, Xw_train, yw_train, cv=3)
    conf_mx = confusion_matrix(yw_train, pred)
    row_sums = conf_mx.sum(axis=1, keepdims=True)
    norm_conf_mx = conf_mx / row_sums          # error rate = cell / row total
    np.fill_diagonal(norm_conf_mx, 0)
    print(name); print(conf_mx); print(norm_conf_mx.round(2)); print()'''),
        md("On raw inputs, most wines of cultivar 3 are read as cultivar 2. Scaling removes nearly all errors."),

        md("""
## 18. Multilabel classification
Several yes/no labels per example. Here, for each biopsy: is it **malignant**, and is the tumour **large** (mean radius above 15)? `KNeighborsClassifier` predicts both at once."""),
        code('''from sklearn.neighbors import KNeighborsClassifier

y_large = X_train[:, 0] > 15
y_multilabel = np.c_[y_train, y_large]
knn_clf = make_pipeline(StandardScaler(), KNeighborsClassifier())
knn_clf.fit(X_train, y_multilabel)
print("first patient [malignant, large]:", knn_clf.predict(X_train[:1]), "| actual:", y_multilabel[0])

y_knn_pred = cross_val_predict(knn_clf, X_train, y_multilabel, cv=3)
print("average F1 over the two labels:", f1_score(y_multilabel, y_knn_pred, average="macro"))'''),
        md("""
## 19. One final check on the test set
Everything so far used the training set only. Once the model is chosen, measure it **once** on the test set:"""),
        code('''sgd_clf.fit(X_train, y_train)
y_test_pred = sgd_clf.predict(X_test)
print("test precision:", precision_score(y_test, y_test_pred))
print("test recall:   ", recall_score(y_test, y_test_pred))
print(confusion_matrix(y_test, y_test_pred))'''),
        md("""
## ✅ What you did
* Part 1: supervised learning with several features, model-based and instance-based learning, the RMSE cost function, underfitting, overfitting, regularisation, test and validation sets.
* Part 2: a binary classifier, cross-validation, the confusion matrix, precision, recall, F1, the precision/recall trade-off, PR and ROC curves, multiclass (OvR, OvO), error analysis and scaling, multilabel classification.

The book's Chapter 3 also covers **multioutput classification** (each label can take many values, e.g. cleaning a noisy image pixel by pixel), with MNIST."""),
        md(FOOTER),
    ]
    save(cells, rel)
