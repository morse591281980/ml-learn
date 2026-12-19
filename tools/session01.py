"""Session 01 notebook: follows the code of Géron, Chapter 1, with ECG data.

Book example -> course example
    GDP per capita            -> QRS duration (ms)
    life satisfaction         -> LVEF (%)
    "Cyprus" (a new country)  -> a new patient with QRS 150 ms
Built by tools/build_notebooks.py.
"""
from build_notebooks import FOOTER, SETUP, code, header, md, save


def session01():
    rel = "notebooks/01_first_ml_model.ipynb"
    cells = [
        header("01", "Your first Machine Learning model", "Chapter 1", "60 min", [
            "Train a model-based learner (linear regression) and use it to predict.",
            "Explain parameters, the cost function, training and inference.",
            "Train an instance-based learner (k-nearest neighbours) and explain hyperparameters.",
            "Recognise overfitting and underfitting, and reduce overfitting with regularisation.",
            "Explain why we keep test and validation sets, and what data mismatch is.",
        ], rel),
        md("""
> 📖 **Book:** this notebook follows the code of Géron Chapter 1, section by section. The book predicts a country's *life satisfaction* from its *GDP per capita*. We do exactly the same steps, predicting a patient's **LVEF** from the **QRS duration** on their ECG.
>
> ▶️ Every cell is complete. Run them in order with **Shift + Enter** and read the text in between."""),
        code(SETUP),

        # ---------------------------------------------------------------- 1
        md("""
## 1. The task
**Can we predict LVEF (%) from the QRS duration (ms) of a patient's ECG?**

In the language of Chapter 1:
* each patient is an **instance**;
* QRS duration is the **feature** (the input, called `X`);
* LVEF is the **label** or **target** (the answer we want, called `y`);
* we have the answers for past patients, so this is **supervised learning**;
* the answer is a number, so it is a **regression** task.

We start with a single feature, exactly as the book does. Later sessions use many features."""),

        # ---------------------------------------------------------------- 2
        md("## 2. Load the data\nThe book loads `lifesat.csv`. We load the course cohort and keep the training patients."),
        code('''cohort = load_cohort()
train = cohort[cohort["split"] == "train"].dropna(subset=["qrs_duration"])
test = cohort[cohort["split"] == "test"].dropna(subset=["qrs_duration"])

X = train[["qrs_duration"]].values     # feature: a table with one column
y = train["lvef"].values               # label: one number per patient
print("Training patients:", len(X), "| test patients:", len(test))'''),
        md("### Visualise the data\nAlways look at the data before modelling. This is the book's scatter plot, with our columns."),
        code('''train.plot(kind="scatter", grid=True, x="qrs_duration", y="lvef", alpha=0.15, figsize=(7, 4.5))
plt.xlabel("QRS duration (ms)"); plt.ylabel("LVEF (%)")
plt.axis([60, 180, 10, 80])
plt.show()'''),
        md("""
There is a trend: patients with a wider QRS tend to have a lower LVEF. There is also a lot of scatter, because QRS alone does not decide the EF. Keep that in mind: no model can be better than the information in its features."""),

        # ---------------------------------------------------------------- 3
        md("""
## 3. Model-based learning: a linear model
We **select a model**: a straight line.

$$\\text{LVEF} = \\theta_0 + \\theta_1 \\times \\text{QRS}$$

$\\theta_0$ (the intercept) and $\\theta_1$ (the slope) are the model's **parameters**. Different values give different lines. **Training** means finding the values that make the line fit the training data best.

This is the book's code, word for word apart from the data:"""),
        code('''from sklearn.linear_model import LinearRegression

model = LinearRegression()   # 1. select a linear model
model.fit(X, y)              # 2. train it

theta0, theta1 = model.intercept_, model.coef_[0]
print(f"theta0 = {theta0:.1f}   theta1 = {theta1:.3f}")
print(f"Learned model: LVEF = {theta0:.1f} + ({theta1:.3f}) x QRS")'''),
        md("Each extra millisecond of QRS lowers the predicted LVEF by about a quarter of a percentage point. Here is the learned line on the data:"),
        code('''xs = np.linspace(60, 180, 100).reshape(-1, 1)
train.plot(kind="scatter", grid=True, x="qrs_duration", y="lvef", alpha=0.15, figsize=(7, 4.5))
plt.plot(xs, model.predict(xs), color="#c4122f", linewidth=3, label="learned line")
plt.xlabel("QRS duration (ms)"); plt.ylabel("LVEF (%)"); plt.axis([60, 180, 10, 80]); plt.legend()
plt.show()'''),
        md("""
### Make a prediction (inference)
The book predicts life satisfaction for Cyprus, a country that wasn't in the training data. We predict for a **new patient with a QRS of 150 ms**."""),
        code('''X_new = [[150]]                 # a new patient: QRS = 150 ms
print(f"Predicted LVEF: {model.predict(X_new)[0]:.1f} %")'''),

        md("""
### What does "fits best" mean? The cost function
To decide which line is best, we need a measure of how bad a line is: a **cost function**. Linear regression uses the squared distance between each point and the line. Here we report its square root, the **RMSE** (root mean squared error), which is in LVEF percentage points.

Training = searching for the parameters with the **lowest cost**. Let's compare the learned line with two lines picked by hand:"""),
        code('''from sklearn.metrics import mean_squared_error

def rmse_of_line(t0, t1):
    predictions = t0 + t1 * X[:, 0]
    return np.sqrt(mean_squared_error(y, predictions))

print(f"Hand-picked line A (flat, 52 %):         RMSE = {rmse_of_line(52, 0.0):.2f}")
print(f"Hand-picked line B (steep):              RMSE = {rmse_of_line(110, -0.55):.2f}")
print(f"Learned line ({theta0:.1f}, {theta1:.3f}):     RMSE = {rmse_of_line(theta0, theta1):.2f}   <- the lowest")'''),
        code('''# The cost for many slopes (intercept re-fitted each time): training finds the bottom of this curve
slopes = np.linspace(-0.6, 0.1, 60)
costs = [rmse_of_line(y.mean() - s * X[:, 0].mean(), s) for s in slopes]
plt.figure(figsize=(7, 3.5))
plt.plot(slopes, costs, color="#16233f", linewidth=2)
plt.axvline(theta1, color="#c4122f", linestyle="--", label=f"learned slope {theta1:.3f}")
plt.xlabel("slope θ1"); plt.ylabel("cost (RMSE)"); plt.legend(); plt.grid(True)
plt.show()'''),

        # ---------------------------------------------------------------- 4
        md("""
## 4. Instance-based learning: k-nearest neighbours
A completely different approach. There is no formula: the model **remembers the training patients**. To predict for a new patient, it finds the **k most similar** patients (here: the closest QRS durations) and averages their LVEF.

The book makes this switch by changing just two lines. So do we:"""),
        code('''from sklearn.neighbors import KNeighborsRegressor

model = KNeighborsRegressor(n_neighbors=3)
model.fit(X, y)
print(f"Predicted LVEF (3 nearest neighbours): {model.predict(X_new)[0]:.1f} %")'''),
        md("""
### k is a hyperparameter
`n_neighbors` is not learned from the data: **we** choose it before training. A setting of the learning algorithm like this is called a **hyperparameter**. Watch what it does:"""),
        code('''fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, k in zip(axes, [1, 25, 500]):
    knn = KNeighborsRegressor(n_neighbors=k).fit(X, y)
    ax.scatter(X[:, 0], y, s=4, alpha=0.12, color="grey")
    ax.plot(xs, knn.predict(xs), color="#257de0", linewidth=2)
    ax.set_title(f"k = {k}"); ax.set_xlabel("QRS duration (ms)"); ax.set_xlim(60, 180); ax.set_ylim(10, 80)
axes[0].set_ylabel("LVEF (%)")
plt.tight_layout(); plt.show()'''),
        md("""
* **k = 1** follows single patients: jumpy and noisy.
* **k = 500** averages so many patients that the curve flattens out.
* Somewhere in between is best. How do we find it? With a **validation set** (section 7)."""),

        md("""
### The same models for classification
If the label is a **category** instead of a number, the task is **classification**. Here: *is LVEF ≤ 45%, yes or no?* Only the label and the class name change:"""),
        code('''from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

y_class = train["lvef_lte_45_flag"].values          # 1 = LVEF <= 45 %, 0 = not

for clf in [LogisticRegression(), KNeighborsClassifier(n_neighbors=25)]:
    clf.fit(X, y_class)
    p = clf.predict_proba(X_new)[0, 1]
    print(f"{type(clf).__name__:22s} probability of LVEF <= 45% at QRS 150 ms: {p:.0%}")'''),

        # ---------------------------------------------------------------- 5
        md("""
## 5. Overfitting and underfitting
**Overfitting:** the model fits the training data too closely, including its noise, and does badly on new patients. It happens when the model is too complex for the amount of data.

**Underfitting:** the model is too simple to capture the real pattern.

The book shows overfitting with a very flexible (high-degree polynomial) model trained on few countries. We do the same with **15 patients**:"""),
        code('''from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

small = train.sample(15, random_state=105)               # only 15 training patients
X_small, y_small = small[["qrs_duration"]].values, small["lvef"].values

# new patients to test on, within the same QRS range (no extrapolation)
lo, hi = X_small.min(), X_small.max()
test_in = test[test["qrs_duration"].between(lo, hi)]
X_test, y_test = test_in[["qrs_duration"]].values, test_in["lvef"].values
xs_in = np.linspace(lo, hi, 200).reshape(-1, 1)

def poly_model(degree):
    return make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler(), LinearRegression())

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, degree in zip(axes, [1, 4, 12]):
    m = poly_model(degree).fit(X_small, y_small)
    ax.scatter(X_test[:, 0], y_test, s=4, alpha=0.15, color="#257de0", label="new patients (test)")
    ax.scatter(X_small[:, 0], y_small, s=40, color="#16233f", label="15 training patients")
    ax.plot(xs_in, m.predict(xs_in), color="#c4122f", linewidth=2)
    ax.set_title(f"degree {degree}"); ax.set_xlabel("QRS duration (ms)"); ax.set_xlim(55, 145); ax.set_ylim(0, 90)
axes[0].set_ylabel("LVEF (%)"); axes[0].legend(loc="lower left", fontsize=8)
plt.tight_layout(); plt.show()'''),
        md("Numbers make it clearer. The **training error** keeps falling as the model gets more flexible, but the **test error** (on patients the model never saw) shoots up:"),
        code('''rows = []
for degree in range(1, 13):
    m = poly_model(degree).fit(X_small, y_small)
    rows.append({"degree": degree,
                 "training error": np.sqrt(mean_squared_error(y_small, m.predict(X_small))),
                 "test error": np.sqrt(mean_squared_error(y_test, m.predict(X_test)))})
errors = pd.DataFrame(rows).set_index("degree")
errors.plot(marker="o", figsize=(7, 4), color=["#16233f", "#c4122f"], grid=True)
plt.ylabel("RMSE (LVEF points)"); plt.title("Training vs. test error")
plt.show()
errors.round(1).T'''),
        md("""
### Fixing overfitting: regularisation
The book lists the cures for overfitting: get more data, reduce noise, or **simplify the model**. **Regularisation** simplifies a model by constraining its parameters. `Ridge` is linear regression with a penalty on large parameters; `alpha` sets how strong it is (another hyperparameter):"""),
        code('''from sklearn.linear_model import Ridge

plt.figure(figsize=(7, 4.5))
plt.scatter(X_small[:, 0], y_small, s=40, color="#16233f", label="15 training patients", zorder=3)
for alpha, colour in [(0, "#c4122f"), (0.1, "#f47230"), (10, "#257de0")]:
    reg = LinearRegression() if alpha == 0 else Ridge(alpha=alpha)
    m = make_pipeline(PolynomialFeatures(12, include_bias=False), StandardScaler(), reg).fit(X_small, y_small)
    rmse = np.sqrt(mean_squared_error(y_test, m.predict(X_test)))
    plt.plot(xs_in, m.predict(xs_in), color=colour, linewidth=2, label=f"degree 12, alpha = {alpha}  (test RMSE {rmse:.1f})")
plt.xlim(55, 145); plt.ylim(0, 90); plt.xlabel("QRS duration (ms)"); plt.ylabel("LVEF (%)"); plt.legend(fontsize=8); plt.grid(True)
plt.show()'''),
        md("Same flexible model, same 15 patients. The stronger the regularisation, the calmer the curve and the lower the test error."),

        # ---------------------------------------------------------------- 6
        md("""
## 6. Non-representative training data
A model can only generalise to patients like the ones it was trained on. The book shows how adding a few missing countries changes the model completely. Here: what if we had trained **only on inpatients**, then used the model in **outpatients**?"""),
        code('''groups = {"inpatients only": train[train["location_setting"] == "inpatient"],
          "outpatients only": train[train["location_setting"] == "outpatient"],
          "all patients": train}
outpatients_test = test[test["location_setting"] == "outpatient"]

plt.figure(figsize=(7, 4.5))
for (name, data), colour in zip(groups.items(), ["#c4122f", "#257de0", "#16233f"]):
    m = LinearRegression().fit(data[["qrs_duration"]].values, data["lvef"].values)
    err = np.sqrt(mean_squared_error(outpatients_test["lvef"], m.predict(outpatients_test[["qrs_duration"]].values)))
    plt.plot(xs, m.predict(xs), color=colour, linewidth=2, label=f"trained on {name}: error in outpatients {err:.2f}")
    print(f"Trained on {name:17s} mean LVEF {data['lvef'].mean():.1f}%  -> RMSE in outpatients {err:.2f}")
plt.xlim(60, 180); plt.ylim(20, 75); plt.xlabel("QRS duration (ms)"); plt.ylabel("predicted LVEF (%)"); plt.legend(fontsize=8); plt.grid(True)
plt.show()'''),
        md("""
The inpatient-trained model has learned a sicker population, so it predicts lower EFs for outpatients. This is **sampling bias**. Always ask: *does my training data represent the patients the model will be used on?*"""),

        # ---------------------------------------------------------------- 7
        md("""
## 7. Testing and validating
To know how well a model will do on **new** patients, keep some patients aside:

| Set | Used for | Analogy |
|---|---|---|
| **Training set** | fitting the parameters | studying the textbook |
| **Validation set** | comparing models and choosing hyperparameters (*model selection*) | practice exams |
| **Test set** | one final estimate of the error on new patients (the *generalisation error*) | the real exam, taken once |

Let's use the validation set to choose `k` for nearest neighbours, then check the winner on the test set **once**:"""),
        code('''val = cohort[cohort["split"] == "val"].dropna(subset=["qrs_duration"])
X_val, y_val = val[["qrs_duration"]].values, val["lvef"].values

results = {}
for k in [1, 3, 10, 30, 100, 300, 1000]:
    knn = KNeighborsRegressor(n_neighbors=k).fit(X, y)
    results[k] = np.sqrt(mean_squared_error(y_val, knn.predict(X_val)))
    print(f"k = {k:5d}   validation RMSE = {results[k]:.2f}")

best_k = min(results, key=results.get)
final = KNeighborsRegressor(n_neighbors=best_k).fit(X, y)
print(f"\\nBest k on validation: {best_k}.  Test RMSE (used once): {np.sqrt(mean_squared_error(test['lvef'], final.predict(test[['qrs_duration']].values))):.2f}")'''),
        md("""
### Data mismatch and the train-dev set
Sometimes the training data differs from the data the model will really see: ECGs from another manufacturer, a different hospital, another country. The book's advice:

1. The **validation and test sets** must look like the real deployment data.
2. Keep an extra **train-dev set**: a slice of the *training* data held out.
   * Good on train-dev but bad on validation → **data mismatch** (the deployment data is different).
   * Bad on train-dev already → the model is **overfitting** the training data.

### No Free Lunch
No model is best for every dataset. Linear regression won today. On other data, nearest neighbours or a neural network might. The only way to know is to try reasonable models and compare them on validation data, which is exactly the workflow of Session 2."""),

        # ---------------------------------------------------------------- 8
        md("""
## 8. Stepping back
* Machine learning makes a program better at a task by **learning from data** instead of following hand-written rules.
* **Model-based** learners (linear regression) learn parameters by minimising a **cost function**. **Instance-based** learners (k-nearest neighbours) compare new cases with stored examples.
* **Hyperparameters** (like `k`, `degree`, `alpha`) are chosen by us, using a **validation set**.
* A model that is too complex for the data **overfits**. A model that is too simple **underfits**. **Regularisation** and more data fight overfitting.
* Training data must **represent** the cases the model will meet. The **test set** estimates performance on new cases, and is used once.

**Next session (Chapter 2):** a complete project with all seven ECG features: preparing the data, pipelines, cross-validation and fine-tuning."""),
        md(FOOTER),
    ]
    save(cells, rel)
