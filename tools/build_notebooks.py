"""Build all course notebooks from this single source file.

    python tools/build_notebooks.py

Why generate notebooks from Python? One place to edit, consistent headers,
setup cells and Colab badges in every notebook, and clean git diffs.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OWNER = "morse591281980"      # replaced by tools/set_github_owner.py
REPO = "ml-learn"


def badge(path: str) -> str:
    url = f"https://colab.research.google.com/github/{OWNER}/{REPO}/blob/main/{path}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


SETUP = '''#@title ▶️ Run this cell first: it installs the course tools (about 20 s)
import sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    !pip -q install --force-reinstall --no-deps "git+https://github.com/morse591281980/ml-learn.git"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cardioml
from cardioml import load_cohort, load_waveforms, plot_12lead, plot_lead, check

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
print("✅ Ready. cardioml version", cardioml.__version__, "| running in", "Colab" if IN_COLAB else "local Jupyter")'''

FOOTER = """---
### 🧭 Where to go next
* Questions? Post them in the course repository's **Discussions** tab (no question is too basic).
* Save your work: **File → Save a copy in Drive** (otherwise your changes are lost when you close the tab).
* ⚠️ The data in this notebook is **synthetic** (computer-generated, EchoNext-shaped). It is for learning the methods only."""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


def header(num, title, chapters, minutes, objectives, path):
    obj = "\n".join(f"{i}. {o}" for i, o in enumerate(objectives, 1))
    return md(f"""
{badge(path)}

# Session {num}: {title}
**Machine Learning for Cardiology PhD Students** · Reference: Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (3rd ed.), **{chapters}** · ⏱ {minutes}

### 🎯 By the end of this session you can
{obj}
""")


def save(cells, rel):
    nb = nbf.v4.new_notebook()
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
# Session 00 - Setup & Python primer (complete)
# =============================================================================
def session00(solution=False):
    rel = "solutions/00_setup_and_python_primer_SOLUTION.ipynb" if solution else "notebooks/00_setup_and_python_primer.ipynb"

    def ex(student, sol):
        return code(sol if solution else student)

    cells = [
        header("00", "Setup & a gentle Python primer", "Preface + online tools", "~60 min, at home, before Session 1", [
            "Open, run and save a Colab notebook.",
            "Use Python variables, lists, functions and `if` statements with clinical numbers.",
            "Handle an ECG signal as a NumPy array and plot it.",
            "Explore a cohort table with pandas (filter, count, group).",
            "Confirm your environment is ready for the rest of the course.",
        ], rel),
        md("""
## 0. How Colab works (2 minutes)
A notebook is a sequence of **cells**:
* **Text cells** (like this one) explain things.
* **Code cells** (grey boxes) contain Python. Click a code cell and press **Shift + Enter** to run it. The output appears below it.

Run cells **from top to bottom**. If something behaves strangely: **Runtime → Restart and run all**.

> 💾 **Important:** this notebook opened from GitHub. To keep your work, choose **File → Save a copy in Drive** now.

👉 Run the setup cell below."""),
        code(SETUP),
        md("""
## 1. Python as a clinical calculator
Python can do arithmetic. A **variable** is a named box that stores a value."""),
        code('''rr_interval_s = 0.8          # RR interval in seconds (text after # is a comment, Python ignores it)
qt_ms = 380                  # QT interval in milliseconds
print("RR =", rr_interval_s, "s and QT =", qt_ms, "ms")'''),
        md("""
### ✏️ Exercise 1.1
Compute the heart rate in beats per minute from the RR interval.

**Formula:** heart rate = 60 ÷ RR interval in seconds. One beat every 0.8 s gives 60 / 0.8 = 75 bpm.

**In Python:** division is `/`, and you can use the variable `rr_interval_s` from the cell above instead of typing 0.8.
Replace the `...` below with your formula, then press **Shift + Enter**."""),
        ex('''heart_rate = ...   # replace ... with your formula
check("s00_heart_rate", heart_rate)''',
           '''heart_rate = 60 / rr_interval_s
check("s00_heart_rate", heart_rate)'''),
        md("""
## 2. Functions: reusable formulas
A **function** takes inputs, does something, and returns a result. Here is a worked example that computes BMI:"""),
        code('''def bmi(weight_kg, height_m):
    return weight_kg / height_m ** 2      # ** means "to the power of"

print(bmi(80, 1.80))                      # use the function'''),
        md("""
Note the pattern: `def`, the function name, the inputs in brackets, a colon, then an **indented** line starting with `return`.

### ✏️ Exercise 2.1
Write a function `qtc_bazett(qt_ms, rr_s)` that returns the Bazett-corrected QT.

**Formula:** QTc = QT ÷ √RR

**In Python:** the square root is `math.sqrt(...)`. So the line you need starts with `return qt_ms / ...`
Replace the `...` inside the function with your `return` line."""),
        ex('''import math

def qtc_bazett(qt_ms, rr_s):
    ...  # your code here

check("s00_qtc_bazett", qtc_bazett)''',
           '''import math

def qtc_bazett(qt_ms, rr_s):
    return qt_ms / math.sqrt(rr_s)

check("s00_qtc_bazett", qtc_bazett)'''),
        md("""
## 3. Decisions with `if`
`if` lets the code choose. Worked example: classify a temperature."""),
        code('''def classify_temp(temp_c):
    if temp_c >= 38:
        return "fever"
    elif temp_c < 35:          # elif = "else if"
        return "hypothermia"
    else:
        return "normal"

print(classify_temp(39.2), classify_temp(34.0), classify_temp(36.8))'''),
        md("""
Each condition ends with a colon, and what happens next is **indented**.

### ✏️ Exercise 3.1
Write `classify_rate(hr)` that returns:
* `"tachycardia"` if hr is above 100,
* `"bradycardia"` if hr is below 60,
* `"normal"` otherwise.

Copy the structure of `classify_temp` above and change the numbers and words."""),
        ex('''def classify_rate(hr):
    ...

check("s00_tachy", classify_rate)''',
           '''def classify_rate(hr):
    if hr > 100:
        return "tachycardia"
    elif hr < 60:
        return "bradycardia"
    else:
        return "normal"

check("s00_tachy", classify_rate)'''),
        md("""
## 4. Lists and NumPy arrays
A **list** holds several values. **NumPy** turns lists into *arrays*: fast, and with built-in maths. In ML, **all data becomes arrays of numbers**."""),
        code('''qrs_list = [88, 96, 104, 120, 112]
qrs = np.array(qrs_list)
print("max:", qrs.max(), "| min:", qrs.min(), "| wide QRS (>110 ms)?", qrs > 110)'''),
        md("### ✏️ Exercise 4.1\nCompute the mean (average) QRS duration of the array `qrs` and store it in `mean_qrs`.\n\n"
           "**In Python:** arrays have a built-in `.mean()`, just like the `.max()` and `.min()` used above."),
        ex('''mean_qrs = ...
check("s00_mean_qrs", mean_qrs)''', '''mean_qrs = qrs.mean()
check("s00_mean_qrs", mean_qrs)'''),
        md("""
## 5. An ECG is just an array
Our ECGs are 10 seconds at 250 samples per second, for 12 leads, so each ECG is an array of shape **(2500, 12)**: 2500 rows (time) × 12 columns (leads). A batch of N ECGs has shape **(N, 2500, 12)**. That is exactly what a neural network will receive in Session 7."""),
        code('''cohort = load_cohort()                       # the cohort table (synthetic)
waves = load_waveforms(cohort.head(3))       # waveforms for the first 3 ECGs
print("waves.shape =", waves.shape, "→ (number of ECGs, time samples, leads)")
plot_lead(waves[0], lead="II");'''),
        code('''plot_12lead(waves[0], title=f"ECG {cohort.ecg_id[0]}  |  age {cohort.age_at_ecg[0]:.0f}, LVEF {cohort.lvef[0]:.0f}%");'''),
        md("""
## 6. pandas: the cohort table
A **DataFrame** is a spreadsheet in Python: one row per ECG, one column per variable. The last columns are **echo-derived labels** (1 = finding present). These are what our models will learn to predict from the ECG."""),
        code('''cohort.head()'''),
        code('''cohort.describe().round(1)'''),
        code('''# How common is each echo finding? (mean of a 0/1 column = proportion)
cohort[cardioml.LABELS].mean().sort_values().plot.barh(color="#2a6fdb", figsize=(7, 3), title="Prevalence of echo findings")
plt.xlabel("proportion of ECGs");'''),
        md("### ✏️ Exercise 6.1\nHow many ECGs have LVEF ≤ 45%? Store the number in `n_low_ef`.\n\n"
           "**In Python:** the column `cohort[\"lvef_lte_45_flag\"]` holds 1 for LVEF ≤ 45% and 0 otherwise, "
           "so adding up the column counts the patients. Use `.sum()`."),
        ex('''n_low_ef = ...
check("s00_n_low_ef", n_low_ef)''', '''n_low_ef = cohort["lvef_lte_45_flag"].sum()
check("s00_n_low_ef", n_low_ef)'''),
        md("### ✏️ Exercise 6.2\nCompute the mean age for each sex (0 = female, 1 = male) and store it in `mean_age_by_sex`.\n\n"
           "**In Python:** `groupby` splits the table into groups and then summarises each one. The pattern is\n"
           "`table.groupby(\"group column\")[\"value column\"].mean()`. Here, the group column is `sex` and the value column is `age_at_ecg`."),
        ex('''mean_age_by_sex = ...
check("s00_mean_age_by_sex", mean_age_by_sex)''',
           '''mean_age_by_sex = cohort.groupby("sex")["age_at_ecg"].mean()
print(mean_age_by_sex)
check("s00_mean_age_by_sex", mean_age_by_sex)'''),
        code('''# One picture worth looking at: does QRS duration differ with low EF?
cohort.boxplot(column="qrs_duration", by="lvef_lte_45_flag", figsize=(5, 4))
plt.suptitle(""); plt.title("QRS duration by LVEF ≤ 45%"); plt.xlabel("LVEF ≤ 45% (0 = no, 1 = yes)"); plt.ylabel("QRS (ms)");'''),
        md("""
> 💡 **This is the core idea of the whole course.** The ECG contains information about the echo findings. Machine learning finds and combines such patterns automatically, across many variables (and later, across the raw waveform)."""),
        md("## 7. Environment check"),
        code('''import sklearn
print("scikit-learn:", sklearn.__version__)
try:
    import tensorflow as tf
    print("TensorFlow:", tf.__version__, "| GPU available:", bool(tf.config.list_physical_devices("GPU")))
except ImportError:
    print("TensorFlow not installed here. That's fine for Sessions 1-5; Colab has it built in.")'''),
        md(FOOTER),
    ]
    save(cells, rel)


# =============================================================================
# Sessions 01-08 - structured notebooks (core content to be completed per session)
# =============================================================================
SESSIONS = [
    dict(num="01", slug="ml_landscape", title="The Machine Learning landscape", ch="Chapter 1", t="60 min",
         obj=["Define ML and say when it is (and is not) the right tool.",
              "Distinguish supervised, unsupervised and self-supervised learning.",
              "Explain batch vs. online and instance- vs. model-based learning.",
              "Name the main challenges: data quantity and quality, representativeness, overfitting, underfitting.",
              "Explain why we need separate training, validation and test sets."],
         sections=["What is Machine Learning? (rules vs. learning from examples)",
                   "Types of ML systems: supervised / unsupervised / self-supervised",
                   "Batch vs. online learning; instance-based vs. model-based",
                   "Main challenges of ML: bad data and bad models",
                   "Testing and validating",
                   "Case study: reading an AI-ECG paper with the Chapter 1 vocabulary"],
         demo='''# Supervised learning in one picture: features (X) → label (y)
cohort = load_cohort()
X = cohort[cardioml.TABULAR_FEATURES]          # what the model sees (from the ECG)
y = cohort["shd_moderate_or_greater_flag"]       # what it must predict (from the echo)
print("X shape:", X.shape, "| y shape:", y.shape)
pd.concat([X, y], axis=1).head()'''),
    dict(num="02", slug="end_to_end_project", title="An end-to-end Machine Learning project", ch="Chapter 2", t="75 min",
         obj=["Frame an ML problem (task, input, label, performance measure).",
              "Create a stratified train/test split and explain why.",
              "Explore and visualise data to find useful features.",
              "Prepare data with scikit-learn pipelines: imputation, scaling, encoding.",
              "Train, cross-validate and fine-tune a model with grid search."],
         sections=["Look at the big picture: framing the problem", "Get the data",
                   "Create a test set (and lock it away)", "Explore and visualise",
                   "Prepare the data: missing values, scaling, pipelines",
                   "Select and train a model", "Cross-validation", "Fine-tune with grid search",
                   "Evaluate on the test set"],
         demo='''cohort = load_cohort()
# Missing values are real-world mess: PR interval / atrial rate are missing when there are no P waves (AF)
cohort[cardioml.TABULAR_FEATURES].isna().mean().round(3).plot.bar(title="Fraction missing per feature", color="#d64545")
plt.ylabel("fraction missing");'''),
    dict(num="03", slug="classification", title="Classification", ch="Chapter 3", t="75 min",
         obj=["Train a binary classifier.",
              "Read a confusion matrix and translate precision / recall into PPV / sensitivity.",
              "Choose a decision threshold using the precision/recall trade-off.",
              "Draw and interpret a ROC curve and AUROC.",
              "Extend to multiclass and multilabel classification."],
         sections=["Training a binary classifier", "Measuring performance with cross-validation",
                   "Confusion matrix", "Precision and recall (= PPV and sensitivity)",
                   "The precision/recall trade-off and choosing a threshold", "The ROC curve",
                   "Multiclass classification", "Multilabel classification (several echo findings at once)",
                   "Error analysis"],
         demo='''from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from cardioml import plot_confusion_clinical, plot_roc

cohort = load_cohort()
train, test = cohort[cohort.split == "train"], cohort[cohort.split == "test"]
X_cols, y_col = cardioml.TABULAR_FEATURES, "lvef_lte_45_flag"
model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(train[X_cols], train[y_col])
scores = model.predict_proba(test[X_cols])[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plot_confusion_clinical(test[y_col], scores >= 0.5, labels=("LVEF > 45%", "LVEF ≤ 45%"), ax=axes[0])
plot_roc(test[y_col], scores, label="logistic regression", ax=axes[1]); plt.tight_layout()'''),
    dict(num="04", slug="training_models", title="How models are trained", ch="Chapter 4", t="75 min",
         obj=["Fit a linear regression and explain what the parameters mean.",
              "Explain gradient descent and the role of the learning rate.",
              "Use learning curves to diagnose underfitting vs. overfitting.",
              "Apply regularisation (ridge, lasso, early stopping).",
              "Explain logistic and softmax regression."],
         sections=["Linear regression (predict LVEF as a number)", "Gradient descent: batch, stochastic, mini-batch",
                   "Polynomial regression", "Learning curves", "The bias/variance trade-off",
                   "Regularised linear models: ridge, lasso, elastic net, early stopping",
                   "Logistic regression (predict LVEF ≤ 45%)", "Softmax regression"],
         demo='''# Gradient descent, visualised: fitting LVEF from QRS duration with three learning rates
cohort = load_cohort().dropna(subset=["qrs_duration"])
x = ((cohort.qrs_duration - cohort.qrs_duration.mean()) / cohort.qrs_duration.std()).to_numpy()
y = cohort.lvef.to_numpy()
rates = {0.02: "too small: slow", 0.3: "about right", 1.03: "too large: diverges"}
fig, axes = plt.subplots(2, 3, figsize=(15, 7), gridspec_kw={"height_ratios": [3, 2]})
for k, (lr, verdict) in enumerate(rates.items()):
    w, b, losses = 0.0, 0.0, []
    ax = axes[0, k]
    ax.scatter(x, y, s=3, alpha=0.15, color="grey")
    for step in range(25):
        pred = w * x + b
        losses.append(np.mean((pred - y) ** 2))
        w -= lr * 2 * np.mean((pred - y) * x)
        b -= lr * 2 * np.mean(pred - y)
        xs = np.linspace(-3, 4, 2)
        ax.plot(xs, w * xs + b, color=plt.cm.viridis(step / 25), lw=1)
    ax.set_ylim(0, 100); ax.set_title(f"learning rate {lr}: {verdict}"); ax.set_xlabel("QRS duration (standardised)")
    axes[1, k].semilogy(losses, "o-", ms=3, color="#d64545"); axes[1, k].set_xlabel("step"); axes[1, k].set_ylabel("error (MSE, log scale)")
axes[0, 0].set_ylabel("LVEF (%)"); plt.tight_layout()'''),
    dict(num="05", slug="trees_ensembles_unsupervised", title="Trees, ensembles & finding structure without labels",
         ch="Chapters 6, 7 (+ selected parts of 8 and 9)", t="90 min",
         obj=["Train and read a decision tree, and explain Gini impurity.",
              "Explain why single trees overfit and how ensembles fix it.",
              "Use random forests and gradient boosting; interpret feature importance.",
              "Reduce dimensionality with PCA and visualise patients in 2-D.",
              "Cluster patients with k-means and discuss phenotyping."],
         sections=["Decision trees: training, visualising, Gini impurity", "Regularising trees",
                   "Voting classifiers and bagging", "Random forests and feature importance", "Boosting",
                   "Dimensionality reduction with PCA", "Clustering with k-means (patient phenotypes)",
                   "Anomaly detection (brief)"],
         demo='''from sklearn.tree import DecisionTreeClassifier, plot_tree
cohort = load_cohort()
train = cohort[cohort.split == "train"]
X = train[cardioml.TABULAR_FEATURES].fillna(train[cardioml.TABULAR_FEATURES].median())
tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, train.shd_moderate_or_greater_flag)
plt.figure(figsize=(16, 6))
plot_tree(tree, feature_names=cardioml.TABULAR_FEATURES, class_names=["no SHD", "SHD"], filled=True, rounded=True, fontsize=9);'''),
    dict(num="06", slug="neural_networks_keras", title="Neural networks with Keras", ch="Chapter 10 (+ key parts of 11)", t="75 min",
         obj=["Explain the perceptron, the multilayer perceptron and backpropagation.",
              "Choose activation functions and an output layer for a task.",
              "Build, compile, train and evaluate a model with the Keras Sequential API.",
              "Use callbacks (early stopping, checkpoints).",
              "Apply dropout and batch normalisation, and pick an optimiser."],
         sections=["From biological to artificial neurons", "The perceptron and the MLP", "Backpropagation, intuitively",
                   "Building an MLP classifier with the Sequential API", "Compiling, training, evaluating",
                   "Callbacks and early stopping", "Training deep networks: initialisation, optimisers, dropout, batch norm (Ch. 11)",
                   "Comparison with Session 5's models"],
         demo='''# A first Keras model on the tabular ECG features (TensorFlow is pre-installed in Colab)
try:
    import tensorflow as tf
except ImportError:
    tf = None
    print("TensorFlow is not installed in this environment. Open the notebook in Colab.")

if tf is not None:
    cohort = load_cohort()
    feats = cardioml.TABULAR_FEATURES
    med = cohort.loc[cohort.split == "train", feats].median()
    def xy(split):
        d = cohort[cohort.split == split]
        return d[feats].fillna(med).to_numpy("float32"), d.shd_moderate_or_greater_flag.to_numpy("float32")
    (Xtr, ytr), (Xva, yva) = xy("train"), xy("val")
    norm = tf.keras.layers.Normalization(); norm.adapt(Xtr)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(len(feats),)), norm,
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=[tf.keras.metrics.AUC(name="auroc")])
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=30, verbose=0)
    pd.DataFrame(hist.history)[["auroc", "val_auroc"]].plot(title="Learning curve (AUROC)", xlabel="epoch");'''),
    dict(num="07", slug="cnns", title="Convolutional neural networks", ch="Chapter 14 (+ 1D convolutions from Chapter 15)", t="75 min",
         obj=["Explain convolution, filters, feature maps and pooling.",
              "Describe classic CNN architectures at a high level.",
              "Build a 1D CNN that reads raw 12-lead ECG waveforms.",
              "Use a pretrained 2D CNN with transfer learning (echo frames).",
              "Compare the waveform CNN with the tabular models of earlier sessions."],
         sections=["Convolution: a filter sliding along a signal", "Filters, feature maps, stacking layers", "Pooling",
                   "CNN architectures (LeNet → ResNet), briefly", "1D CNN on 12-lead ECG waveforms",
                   "Pretrained models and transfer learning (echo frames)", "Waveform CNN vs. tabular model: what did we gain?"],
         demo='''# Convolution as template matching: slide a QRS-shaped filter along lead II
cohort = load_cohort()
wave = load_waveforms(cohort.head(1))[0]
lead_ii = wave[:, 1]
t = np.arange(-12, 13)
qrs_filter = np.exp(-0.5 * (t / 3.0) ** 2) - 0.3 * np.exp(-0.5 * (t / 8.0) ** 2)   # a "QRS detector"
response = np.convolve(lead_ii, qrs_filter[::-1], mode="same")
fig, axes = plt.subplots(3, 1, figsize=(12, 6), gridspec_kw={"height_ratios": [2, 1, 2]})
axes[0].plot(np.arange(2500) / 250, lead_ii, color="black", lw=0.8); axes[0].set_title("Input: lead II")
axes[1].plot(t, qrs_filter, color="#2a6fdb", lw=2); axes[1].set_title("Filter (learned automatically in a CNN)")
axes[2].plot(np.arange(2500) / 250, response, color="#d64545"); axes[2].set_title("Feature map: high where the filter matches (QRS complexes)")
axes[2].set_xlabel("time (s)"); plt.tight_layout()'''),
    dict(num="08", slug="ml_in_practice", title="ML in practice and in research", ch="End of Chapter 2, parts of Chapter 19, plus extra material", t="60 min",
         obj=["Recognise and prevent data leakage (split by patient!).",
              "Explain internal vs. external validation and dataset shift.",
              "Assess and fix calibration.",
              "Use interpretability tools (feature importance, saliency) with appropriate caution.",
              "Critically read and report an ML paper (TRIPOD+AI)."],
         sections=["Data leakage: the most common mistake", "Splitting by patient vs. by ECG",
                   "Internal vs. external validation; dataset shift", "Calibration and recalibration",
                   "Interpretability: feature importance and saliency maps", "Reporting guidelines (TRIPOD+AI, CLAIM)",
                   "Journal club: dissect a published AI-ECG paper", "Your PhD project as an ML problem"],
         demo='''# How many ECGs per patient? If one patient's ECGs end up in both train and test, the model can "recognise" the patient.
cohort = load_cohort()
per_patient = cohort.groupby("patient_id").size()
per_patient.value_counts().sort_index().plot.bar(color="#2a6fdb", title="ECGs per patient")
plt.xlabel("number of ECGs"); plt.ylabel("patients")
print("Patients appearing in more than one split:", (cohort.groupby("patient_id").split.nunique() > 1).sum(), "(should be 0)")'''),
]


def session_skeleton(s):
    rel = f"notebooks/{s['num']}_{s['slug']}.ipynb"
    cells = [header(s["num"], s["title"], s["ch"], s["t"], s["obj"], rel),
             md(f"""
> 📖 **Before class:** read {s['ch']} of Géron. Skim the code and focus on the concepts; we do the coding together.
>
> 🚧 *Instructor note: this notebook has its structure and a warm-up demo. Concept explanations, visuals and exercises (with `check()` feedback and a matching solution notebook) are added in the build phase for this session.*"""),
             code(SETUP),
             md("## 🔥 Warm-up demo\nRun this to see the session's key idea in one picture."),
             code(s["demo"])]
    for i, sec in enumerate(s["sections"], 1):
        cells.append(md(f"## {i}. {sec}\n\n*Content coming in this session's build phase.*"))
    cells.append(md(FOOTER))
    save(cells, rel)


if __name__ == "__main__":
    session00()
    session00(solution=True)
    for s in SESSIONS:
        session_skeleton(s)
