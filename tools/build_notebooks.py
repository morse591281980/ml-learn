"""Build all course notebooks from this single source file.

    python tools/build_notebooks.py

Why generate notebooks from Python? One place to edit, consistent headers,
setup cells and Colab badges in every notebook, and clean git diffs.
Each session follows the matching chapter of Géron, Hands-On Machine Learning
with Scikit-Learn, Keras & TensorFlow (3rd ed.), using the book's own datasets.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OWNER = "morse591281980"      # replaced by tools/set_github_owner.py
REPO = "ml-learn"
COURSE = "Hands-On Machine Learning: a 10-hour course"


def badge(path: str) -> str:
    url = f"https://colab.research.google.com/github/{OWNER}/{REPO}/blob/main/{path}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


SETUP = '''#@title ▶️ Run this cell first
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

# the book's plot settings
plt.rc("font", size=12)
plt.rc("axes", labelsize=14, titlesize=14)
plt.rc("legend", fontsize=12)
plt.rc("xtick", labelsize=10)
plt.rc("ytick", labelsize=10)

np.random.seed(42)  # make the outputs the same on every run
IN_COLAB = "google.colab" in sys.modules
print("✅ Ready | scikit-learn", sklearn.__version__, "| running in", "Colab" if IN_COLAB else "local Jupyter")'''

FOOTER = """---
### 🧭 Where to go next
* Questions? Post them in the course repository's **Discussions** tab (no question is too basic).
* Save your work: **File → Save a copy in Drive** (otherwise your changes are lost when you close the tab).
* The book's own notebooks, with every code example: [github.com/ageron/handson-ml3](https://github.com/ageron/handson-ml3)."""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


def header(num, title, chapters, minutes, objectives, path):
    obj = "\n".join(f"{i}. {o}" for i, o in enumerate(objectives, 1))
    return md(f"""
{badge(path)}

# Session {num}: {title}
**{COURSE}** · Reference: Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (3rd ed.), **{chapters}** · ⏱ {minutes}

### 🎯 By the end of this session you can
{obj}
""")


def save(cells, rel):
    nb = nbf.v4.new_notebook()
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:03d}"          # stable ids: clean git diffs
    nb["cells"] = cells
    nb["metadata"] = {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    out = ROOT / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)
    print("wrote", rel)


# =============================================================================
# Session 00 - Setup & Python primer (fully worked)
# =============================================================================
def session00():
    rel = "notebooks/00_setup_and_python_primer.ipynb"
    cells = [
        header("00", "Setup & a gentle Python primer", "Preface + the book's online tutorials", "~60 min, at home, before Session 1", [
            "Open, run and save a Colab notebook.",
            "Read Python variables, functions and `if` statements.",
            "Work with numbers in NumPy arrays.",
            "Explore a table with pandas and plot it.",
            "Confirm your environment is ready for the rest of the course.",
        ], rel),
        md("""
## 0. How Colab works (2 minutes)
A notebook is a sequence of **cells**:
* **Text cells** (like this one) explain things.
* **Code cells** (grey boxes) contain Python. Click a code cell and press **Shift + Enter** to run it. The output appears below it.

Every cell in this notebook is complete: **run them in order and read the explanations**. There is nothing to fill in.
If something behaves strangely: **Runtime → Restart and run all**.

> 💾 To keep your own copy, choose **File → Save a copy in Drive**.

👉 Run the setup cell below."""),
        code(SETUP),
        md("""
## 1. Python as a calculator
Python does arithmetic. A **variable** is a named box that stores a value."""),
        code('''temperature_c = 21.5          # a temperature in degrees Celsius (text after # is a comment)
price = 12.0                  # a price in euros
quantity = 3
print("Temperature:", temperature_c, "°C | total price:", price * quantity, "€")'''),
        md("""
### Example 1.1: converting Celsius to Fahrenheit
**Formula:** °F = °C × 9 / 5 + 32. In Python, `*` multiplies and `/` divides."""),
        code('''temperature_f = temperature_c * 9 / 5 + 32
print(temperature_c, "°C is", temperature_f, "°F")'''),
        md("""
## 2. Functions: reusable formulas
A **function** takes inputs, does something, and returns a result:"""),
        code('''def celsius_to_fahrenheit(celsius):
    return celsius * 9 / 5 + 32

print(celsius_to_fahrenheit(0), celsius_to_fahrenheit(100))'''),
        md("""
Note the pattern: `def`, the function name, the inputs in brackets, a colon, then an **indented** line starting with `return`.

### Example 2.1: percentage change
**Formula:** change = (new − old) ÷ old × 100."""),
        code('''def percent_change(old, new):
    return (new - old) / old * 100

print(f"{percent_change(80, 92):.1f} %")    # f-strings format numbers: .1f = one decimal'''),
        md("""
## 3. Decisions with `if`
`if` lets the code choose. Each condition ends with a colon, and what happens next is **indented**."""),
        code('''def describe_temperature(celsius):
    if celsius >= 25:
        return "hot"
    elif celsius < 10:          # elif = "else if"
        return "cold"
    else:
        return "mild"

print(describe_temperature(30), describe_temperature(5), describe_temperature(18))'''),
        md("""
## 4. Lists and NumPy arrays
A **list** holds several values. **NumPy** turns lists into *arrays*: fast, and with built-in maths. In machine learning, **all data becomes arrays of numbers**."""),
        code('''temperatures = np.array([12.5, 15.0, 21.5, 19.0, 8.0, 24.5, 17.0])   # one week
print("mean:", temperatures.mean(), "| max:", temperatures.max(), "| min:", temperatures.min())
print("days above 18 °C:", temperatures > 18)
print("how many:", (temperatures > 18).sum())'''),
        md("""
An array has a **shape**. A table of 7 rows and 2 columns has shape `(7, 2)`. scikit-learn expects the features `X` as a 2-D array: one row per example, one column per feature."""),
        code('''X = np.array([[1, 10], [2, 20], [3, 30]])
print(X.shape, "-> 3 rows (examples), 2 columns (features)")'''),
        md("""
## 5. pandas: tables of data
A **DataFrame** is a spreadsheet in Python. We load the dataset used in Chapter 1 of the book: life satisfaction and GDP per capita for 36 countries."""),
        code('''data_root = "https://github.com/ageron/data/raw/main/"
countries = pd.read_csv(data_root + "lifesat/lifesat_full.csv")
countries.head()'''),
        code('''countries.describe().round(2)'''),
        md("### Example 5.1: sorting and filtering"),
        code('''# the five richest countries
countries.sort_values("GDP per capita (USD)", ascending=False).head(5)'''),
        code('''# countries with life satisfaction of 7.5 or more
countries[countries["Life satisfaction"] >= 7.5]'''),
        md("### Example 5.2: grouping\n`groupby` splits the table into groups and summarises each one. Here: average life satisfaction for countries above and below a GDP of $40,000."),
        code('''countries["GDP above 40k"] = countries["GDP per capita (USD)"] > 40_000
countries.groupby("GDP above 40k")["Life satisfaction"].mean().round(2)'''),
        md("## 6. A first plot\nThe question Chapter 1 asks: *does money make people happier?*"),
        code('''countries.plot(kind="scatter", grid=True, x="GDP per capita (USD)", y="Life satisfaction")
plt.show()'''),
        md("""
> 💡 **This is the core idea of the course.** There is a pattern in the data, but it isn't a simple rule. Machine learning finds and uses such patterns automatically. In Session 1 we train our first model on exactly this data."""),
        md("## 7. Environment check"),
        code('''print("scikit-learn:", sklearn.__version__)
try:
    import tensorflow as tf
    print("TensorFlow:", tf.__version__, "| GPU available:", bool(tf.config.list_physical_devices("GPU")))
except ImportError:
    print("TensorFlow not installed here. That's fine for Sessions 1-5; Colab has it built in.")'''),
        md(FOOTER),
    ]
    save(cells, rel)


# =============================================================================
# Sessions 02-08 - structure from the book (full content in each build phase)
# =============================================================================
SESSIONS = [
    dict(num="02", slug="end_to_end_project", title="An end-to-end Machine Learning project", ch="Chapter 2", t="75 min",
         obj=["Frame a problem and choose a performance measure.",
              "Create a test set, including stratified sampling.",
              "Explore and visualise the data to gain insights.",
              "Prepare data with scikit-learn: cleaning, encoding, scaling, custom transformers and pipelines.",
              "Train models, evaluate them with cross-validation and fine-tune them with grid search."],
         data="California housing (the book's dataset)",
         sections=["Look at the big picture", "Get the data", "Create a test set",
                   "Explore and visualise the data", "Prepare the data for ML algorithms",
                   "Select and train a model", "Fine-tune your model", "Launch, monitor and maintain your system"]),
    dict(num="03", slug="classification", title="Classification", ch="Chapter 3", t="75 min",
         obj=["Train a binary classifier.",
              "Measure accuracy with cross-validation and explain why it can mislead.",
              "Read a confusion matrix; compute precision, recall and F1.",
              "Use the precision/recall trade-off and the ROC curve to choose a threshold.",
              "Extend to multiclass, multilabel and multioutput classification."],
         data="MNIST handwritten digits (the book's dataset)",
         sections=["MNIST", "Training a binary classifier", "Performance measures", "The confusion matrix",
                   "Precision and recall", "The precision/recall trade-off", "The ROC curve",
                   "Multiclass classification", "Error analysis", "Multilabel and multioutput classification"]),
    dict(num="04", slug="training_models", title="Training models", ch="Chapter 4", t="75 min",
         obj=["Solve linear regression with the normal equation and with gradient descent.",
              "Compare batch, stochastic and mini-batch gradient descent.",
              "Fit polynomial models and read learning curves.",
              "Regularise linear models: ridge, lasso, elastic net, early stopping.",
              "Explain logistic and softmax regression."],
         data="generated data and the iris dataset (as in the book)",
         sections=["Linear regression and the normal equation", "Gradient descent: batch, stochastic, mini-batch",
                   "Polynomial regression", "Learning curves", "Regularised linear models",
                   "Logistic regression", "Softmax regression"]),
    dict(num="05", slug="trees_ensembles_unsupervised", title="Trees, ensembles & unsupervised learning",
         ch="Chapters 6, 7 (+ selected parts of 8 and 9)", t="90 min",
         obj=["Train, visualise and regularise a decision tree.",
              "Explain voting, bagging, random forests and boosting.",
              "Use feature importance from a random forest.",
              "Reduce dimensionality with PCA.",
              "Cluster data with k-means."],
         data="iris, moons and MNIST (as in the book)",
         sections=["Training and visualising a decision tree", "Making predictions and the CART algorithm",
                   "Regularisation hyperparameters", "Voting classifiers", "Bagging and random forests",
                   "Boosting", "PCA (Chapter 8)", "k-means clustering (Chapter 9)"]),
    dict(num="06", slug="neural_networks_keras", title="Neural networks with Keras", ch="Chapter 10 (+ key parts of 11)", t="75 min",
         obj=["Explain the perceptron, the multilayer perceptron and backpropagation.",
              "Build, compile, train and evaluate a model with the Keras Sequential API.",
              "Build a regression MLP.",
              "Use callbacks such as early stopping.",
              "Apply key training techniques from Chapter 11: initialisation, optimisers, dropout, batch normalisation."],
         data="Fashion MNIST and California housing (as in the book)",
         sections=["From biological to artificial neurons", "The perceptron and the multilayer perceptron",
                   "Backpropagation", "An image classifier with the Sequential API", "A regression MLP",
                   "Callbacks and early stopping", "Fine-tuning hyperparameters",
                   "Training deep networks (Chapter 11, selected)"]),
    dict(num="07", slug="cnns", title="Convolutional neural networks", ch="Chapter 14 (+ 1D convolutions from Chapter 15)", t="75 min",
         obj=["Explain convolutional layers, filters, feature maps and pooling.",
              "Describe classic CNN architectures.",
              "Build a CNN with Keras.",
              "Use a pretrained model and transfer learning.",
              "Apply 1D convolutions to sequences."],
         data="Fashion MNIST, sample images and the flowers dataset (as in the book)",
         sections=["The architecture of the visual cortex", "Convolutional layers", "Pooling layers",
                   "CNN architectures", "Implementing a CNN with Keras", "Using pretrained models",
                   "Transfer learning", "1D convolutions for sequences (Chapter 15)"]),
    dict(num="08", slug="ml_in_practice", title="Machine Learning in practice", ch="Chapter 2 (launch & monitor) and Chapter 19 (selected)", t="60 min",
         obj=["Save and load a trained model.",
              "Explain how models are deployed and monitored.",
              "Recognise data snooping and data leakage.",
              "Detect performance drops and plan retraining.",
              "Use the end-of-project checklist from the book's appendix."],
         data="models from earlier sessions",
         sections=["Saving and loading models", "Serving a model", "Monitoring and retraining",
                   "Data snooping and leakage", "The Machine Learning project checklist", "Course wrap-up"]),
]


def session_skeleton(s):
    rel = f"notebooks/{s['num']}_{s['slug']}.ipynb"
    cells = [header(s["num"], s["title"], s["ch"], s["t"], s["obj"], rel),
             md(f"""
> 📖 **Before class:** read {s['ch']} of Géron. Focus on the ideas; we run the code together.
>
> **Data:** {s['data']}.
>
> 🚧 *This notebook shows the session's structure. The fully worked code and explanations are added when this session is built.*"""),
             code(SETUP)]
    for i, sec in enumerate(s["sections"], 1):
        cells.append(md(f"## {i}. {sec}\n\n*Content coming in this session's build phase.*"))
    cells.append(md(FOOTER))
    save(cells, rel)


if __name__ == "__main__":
    session00()
    from session01 import session01
    session01()
    for s in SESSIONS:
        session_skeleton(s)
