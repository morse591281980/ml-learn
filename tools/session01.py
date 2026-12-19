"""Session 01 notebook: Géron, Chapter 1 (The Machine Learning Landscape).

Follows the book's own notebook (ageron/handson-ml3, 01_the_machine_learning_landscape.ipynb)
and uses the book's data: OECD life satisfaction vs. GDP per capita.
Built by tools/build_notebooks.py.
"""
from build_notebooks import FOOTER, SETUP, code, header, md, save


def session01():
    rel = "notebooks/01_the_machine_learning_landscape.ipynb"
    cells = [
        header("01", "The Machine Learning landscape", "Chapter 1", "60 min", [
            "Train a model-based learner (linear regression) and make a prediction with it.",
            "Explain parameters, the cost function, training and inference.",
            "Swap in an instance-based learner (k-nearest neighbours) and explain hyperparameters.",
            "Recognise non-representative data, overfitting and underfitting.",
            "Use regularisation to reduce overfitting.",
        ], rel),
        md("""
> 📖 This notebook follows the code of **Géron, Chapter 1**, with the same data: does money make people happier? We predict a country's **life satisfaction** (OECD Better Life Index) from its **GDP per capita** (World Bank).
>
> ▶️ Every cell is complete. Run them in order with **Shift + Enter** and read the text in between."""),
        code(SETUP),

        # ------------------------------------------------------------ 1
        md("""
## 1. Code Example 1-1: a complete machine-learning program
This is the book's first program. In a few lines it:
1. downloads the data,
2. plots it,
3. **selects a model** (a linear model),
4. **trains** it,
5. **makes a prediction** for a country that isn't in the data: Cyprus."""),
        code('''import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Download and prepare the data
data_root = "https://github.com/ageron/data/raw/main/"
lifesat = pd.read_csv(data_root + "lifesat/lifesat.csv")
X = lifesat[["GDP per capita (USD)"]].values
y = lifesat[["Life satisfaction"]].values

# Visualize the data
lifesat.plot(kind="scatter", grid=True,
             x="GDP per capita (USD)", y="Life satisfaction")
plt.axis([23_500, 62_500, 4, 9])
plt.show()

# Select a linear model
model = LinearRegression()

# Train the model
model.fit(X, y)

# Make a prediction for Cyprus
X_new = [[37_655.2]]  # Cyprus' GDP per capita in 2020
print(model.predict(X_new))  # outputs [[6.30165767]]'''),
        md("""
**Vocabulary from Chapter 1**
* Each country is an **instance** (a sample).
* GDP per capita is the **feature**, collected in `X`.
* Life satisfaction is the **label** (or target), collected in `y`.
* The labels are known for every training example, so this is **supervised learning**.
* The label is a number, so the task is **regression**."""),
        code('''lifesat.head()'''),

        # ------------------------------------------------------------ 2
        md("""
## 2. Model-based learning: what did `fit()` do?
The model is a straight line with two **parameters**, θ₀ (intercept) and θ₁ (slope):

$$\\text{life satisfaction} = \\theta_0 + \\theta_1 \\times \\text{GDP per capita}$$

Different parameter values give different lines. Here are three lines picked by hand, as in the book:"""),
        code('''gdppc_col, lifesat_col = "GDP per capita (USD)", "Life satisfaction"
min_gdp, max_gdp, min_life_sat, max_life_sat = 23_500, 62_500, 4, 9

lifesat.plot(kind="scatter", figsize=(6, 4), grid=True, x=gdppc_col, y=lifesat_col)
xs = np.linspace(min_gdp, max_gdp, 1000)
for theta0, theta1, colour in [(4.2, 0, "r"), (10, -9e-5, "g"), (3, 8e-5, "b")]:
    plt.plot(xs, theta0 + theta1 * xs, colour, label=f"θ0 = {theta0}, θ1 = {theta1:.0e}")
plt.axis([min_gdp, max_gdp, min_life_sat, max_life_sat]); plt.legend(fontsize=9)
plt.show()'''),
        md("""
To choose the best line we need a **performance measure**: either a *utility function* (how good the model is) or a **cost function** (how bad it is). For linear regression the usual cost is the distance between the line's predictions and the training examples.

**Training** = letting the algorithm find the parameters that minimise the cost. These are the values it found:"""),
        code('''model = LinearRegression().fit(X, y)
t0, t1 = model.intercept_[0], model.coef_.ravel()[0]
print(f"θ0 = {t0:.2f}, θ1 = {t1:.2e}")

lifesat.plot(kind="scatter", figsize=(6, 4), grid=True, x=gdppc_col, y=lifesat_col)
plt.plot(xs, t0 + t1 * xs, "b", label="best fit")

cyprus_gdp = 37_655.2
cyprus_pred = model.predict([[cyprus_gdp]])[0, 0]
plt.plot([cyprus_gdp, cyprus_gdp], [min_life_sat, cyprus_pred], "r--")
plt.plot(cyprus_gdp, cyprus_pred, "ro")
plt.text(cyprus_gdp + 1000, 5.0, f"Prediction for Cyprus = {cyprus_pred:.2f}", color="r")
plt.axis([min_gdp, max_gdp, min_life_sat, max_life_sat]); plt.legend()
plt.show()'''),
        md("Using the trained model on a new case is called **inference**."),

        md("""
### How "bad" is each line? Computing the cost
Linear regression's cost is based on the squared errors. Here is its square root, the **RMSE** (root mean squared error), for the hand-picked lines and the trained one:"""),
        code('''from sklearn.metrics import mean_squared_error

def rmse(theta0, theta1):
    return np.sqrt(mean_squared_error(y, theta0 + theta1 * X))

for name, (a, b) in {"red (flat)": (4.2, 0), "green": (10, -9e-5), "blue": (3, 8e-5),
                     "trained model": (t0, t1)}.items():
    print(f"{name:15s} RMSE = {rmse(a, b):.3f}")'''),

        # ------------------------------------------------------------ 3
        md("""
## 3. Instance-based learning: k-nearest neighbours
Instead of learning parameters, an instance-based model **remembers the training examples** and compares new cases with them. To predict Cyprus, k-nearest neighbours looks at the k countries with the closest GDP and averages their life satisfaction.

In the book, switching models takes just two lines:"""),
        code('''# Select a 3-Nearest Neighbors regression model
from sklearn.neighbors import KNeighborsRegressor

model = KNeighborsRegressor(n_neighbors=3)

# Train the model
model.fit(X, y)

# Make a prediction for Cyprus
print(model.predict(X_new))  # outputs [[6.33333333]]'''),
        md("How it got 6.33: it found the three countries with the GDP closest to Cyprus and averaged their life satisfaction."),
        code('''distances, indices = model.kneighbors(X_new)
neighbours = lifesat.iloc[indices[0]][["GDP per capita (USD)", "Life satisfaction"]]
print(neighbours.to_string(index=False))
print("average life satisfaction =", round(neighbours["Life satisfaction"].mean(), 2))'''),
        md("""
### `n_neighbors` is a hyperparameter
`n_neighbors` isn't learned from the data: you set it before training. A setting of the learning algorithm like this is called a **hyperparameter**. Here is what it changes:"""),
        code('''fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, k in zip(axes, [1, 3, 10]):
    knn = KNeighborsRegressor(n_neighbors=k).fit(X, y)
    ax.scatter(X, y)
    ax.plot(xs, knn.predict(xs.reshape(-1, 1)), "b")
    ax.set_title(f"k = {k}"); ax.set_xlabel(gdppc_col); ax.grid(True)
    ax.axis([min_gdp, max_gdp, min_life_sat, max_life_sat])
axes[0].set_ylabel(lifesat_col)
plt.tight_layout(); plt.show()'''),

        # ------------------------------------------------------------ 4
        md("""
## 4. Main challenge: non-representative training data
`lifesat.csv` only contains countries with a GDP per capita between \\$23,500 and \\$62,500. The full dataset has more countries. What happens if we train on all of them?"""),
        code('''full_country_stats = pd.read_csv(data_root + "lifesat/lifesat_full.csv").set_index("Country")
missing_data = full_country_stats[(full_country_stats[gdppc_col] < min_gdp) |
                                  (full_country_stats[gdppc_col] > max_gdp)]
missing_data'''),
        code('''Xfull = full_country_stats[[gdppc_col]].values
yfull = full_country_stats[[lifesat_col]].values
lin_reg_full = LinearRegression().fit(Xfull, yfull)
t0full, t1full = lin_reg_full.intercept_[0], lin_reg_full.coef_.ravel()[0]

full_country_stats.plot(kind="scatter", figsize=(9, 3.5), x=gdppc_col, y=lifesat_col, grid=True)
missing_data.plot(kind="scatter", x=gdppc_col, y=lifesat_col, marker="s", color="r", ax=plt.gca())
X_wide = np.linspace(0, 115_000, 1000)
plt.plot(X_wide, t0 + t1 * X_wide, "b:", label="linear model on partial data")
plt.plot(X_wide, t0full + t1full * X_wide, "k", label="linear model on all data")
plt.axis([0, 115_000, min_life_sat, max_life_sat]); plt.legend(loc="lower right")
plt.show()'''),
        md("""
With the missing countries (red squares) the model changes a lot. Very poor and very rich countries don't follow the trend. The partial-data model was trained on **non-representative data**, so it wouldn't generalise well.

Two dangers named in the book:
* **Sampling noise**: the sample is too small, so it's non-representative by chance.
* **Sampling bias**: the way the data was collected is flawed, even with a large sample."""),

        # ------------------------------------------------------------ 5
        md("""
## 5. Main challenge: overfitting
A model that is too complex can fit the training data very well and still be useless for new data. The book shows a degree-10 polynomial on the full data:"""),
        code('''from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

pipeline_reg = Pipeline([
    ("poly", PolynomialFeatures(degree=10, include_bias=False)),
    ("scal", StandardScaler()),
    ("lin", LinearRegression())])
pipeline_reg.fit(Xfull, yfull)

full_country_stats.plot(kind="scatter", figsize=(9, 3.5), x=gdppc_col, y=lifesat_col, grid=True)
plt.plot(X_wide, pipeline_reg.predict(X_wide[:, np.newaxis]))
plt.axis([0, 115_000, min_life_sat, max_life_sat])
plt.show()'''),
        md("""
It passes close to every training country, but would you trust its predictions between them?

### Complex models also find patterns in noise
The book's example: countries with a **w** in their name tend to have high life satisfaction. A complex model could pick up that rule, although it's pure chance:"""),
        code('''w_countries = [c for c in full_country_stats.index if "W" in c.upper()]
full_country_stats.loc[w_countries][lifesat_col]'''),
        md("""
### How to reduce overfitting
* Simplify the model: fewer parameters, fewer features, or constraints.
* Gather more training data.
* Reduce noise in the data: fix errors, remove outliers.

Constraining a model to make it simpler is called **regularisation**. The book trains a regularised linear model (`Ridge`) on the partial data. Its slope is pushed towards zero, and it ends up closer to the model trained on all the data:"""),
        code('''from sklearn.linear_model import Ridge

country_stats = lifesat.set_index("Country")
ridge = Ridge(alpha=10**9.5)
ridge.fit(country_stats[[gdppc_col]], country_stats[[lifesat_col]])
t0ridge, t1ridge = ridge.intercept_[0], ridge.coef_.ravel()[0]

country_stats.plot(kind="scatter", x=gdppc_col, y=lifesat_col, figsize=(9, 3.5))
missing_data.plot(kind="scatter", x=gdppc_col, y=lifesat_col, marker="s", color="r", grid=True, ax=plt.gca())
plt.plot(X_wide, t0 + t1 * X_wide, "b:", label="linear model on partial data")
plt.plot(X_wide, t0full + t1full * X_wide, "k-", label="linear model on all data")
plt.plot(X_wide, t0ridge + t1ridge * X_wide, "b--", label="regularized linear model on partial data")
plt.legend(loc="lower right"); plt.axis([0, 115_000, min_life_sat, max_life_sat])
plt.show()'''),
        md("""
The strength of regularisation (`alpha`) is a **hyperparameter**: set before training and held constant during it.

**Underfitting** is the opposite problem: the model is too simple to learn the structure of the data, like a straight line for a curved trend. Fixes: a more powerful model, better features, or fewer constraints."""),

        # ------------------------------------------------------------ 6
        md("""
## 6. Testing and validating
The only way to know how well a model generalises is to try it on **new cases**. So we split the data:

| Set | Purpose |
|---|---|
| **Training set** | train the model |
| **Validation set** | compare models and tune hyperparameters (**model selection**) |
| **Test set** | estimate the **generalisation error** once, at the very end |

If the training error is low but the generalisation error is high, the model is overfitting.

**Data mismatch.** Sometimes the training data isn't perfectly like the data the model will see in production. The book's example: a flower app trained on millions of web photos, but used on photos taken with phones. Make sure the validation and test sets are *only* production-like data. Then hold out part of the training data as a **train-dev set**:
* poor on train-dev → the model overfits the training set;
* good on train-dev but poor on validation → data mismatch.

**No Free Lunch.** If you make no assumptions about the data, no model is guaranteed to work better than another (David Wolpert, 1996). In practice you make reasonable assumptions and evaluate a few reasonable models.

Let's estimate the generalisation error of three models by holding out a quarter of the countries:"""),
        code('''from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(Xfull, yfull, test_size=0.25, random_state=42)

for name, mdl in [("linear regression", LinearRegression()),
                  ("3-nearest neighbours", KNeighborsRegressor(n_neighbors=3)),
                  ("degree-10 polynomial", pipeline_reg)]:
    mdl.fit(X_train, y_train)
    train_rmse = np.sqrt(mean_squared_error(y_train, mdl.predict(X_train)))
    test_rmse = np.sqrt(mean_squared_error(y_test, mdl.predict(X_test)))
    print(f"{name:22s} training RMSE {train_rmse:5.2f}   test RMSE {test_rmse:7.2f}")'''),
        md("""
The degree-10 polynomial has the lowest training error, but its test error is enormous: away from the training countries its curve swings wildly, so its predictions for new countries are nonsense. That is overfitting, measured. With only 36 countries these numbers are noisy. Chapter 2 shows how **cross-validation** gives more reliable estimates.

## 7. Stepping back
What to remember from Chapter 1:
* A machine-learning program improves at a task by learning from examples, rather than from rules someone wrote by hand.
* ML systems differ in how they are supervised, whether they learn in batches or online, and whether they generalise from stored examples (instance-based) or from fitted parameters (model-based).
* A typical project: collect a training set, choose a model, let the algorithm fit it, then use it on new cases.
* Performance suffers when the training data is too small, unrepresentative, noisy or full of irrelevant features, and when the model is too simple (underfitting) or too complex (overfitting).

**Next session:** Chapter 2, an end-to-end machine learning project."""),
        md(FOOTER),
    ]
    save(cells, rel)
