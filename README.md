# Machine Learning for Cardiology PhD Students

A 10-hour, hands-on introduction to machine learning for medical specialists doing PhD research in **ECG and echocardiography**. No prior programming or advanced maths needed.

📖 **Reference book:** Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, 3rd edition (O'Reilly, 2022).
🫀 **Running example:** predicting echo findings (low EF, LV hypertrophy, valve disease, structural heart disease) from the ECG, in the style of the EchoNext / EchoNext-Mini studies.
💻 **Zero installation:** everything runs in your browser on Google Colab. Click a badge below.

---

## 🗓 Sessions

| # | Session | Book | Time | Notebook |
|---|---|---|---|---|
| 00 | Setup & a gentle Python primer *(homework before Session 1)* | – | ~60 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/00_setup_and_python_primer.ipynb) |
| 01 | Your first Machine Learning model | Ch. 1 | 60 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/01_first_ml_model.ipynb) |
| 02 | An end-to-end ML project | Ch. 2 | 75 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/02_end_to_end_project.ipynb) |
| 03 | Classification | Ch. 3 | 75 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/03_classification.ipynb) |
| 04 | How models are trained | Ch. 4 | 75 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/04_training_models.ipynb) |
| 05 | Trees, ensembles & unsupervised learning | Ch. 6, 7 (+8, 9) | 90 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/05_trees_ensembles_unsupervised.ipynb) |
| 06 | Neural networks with Keras | Ch. 10 (+11) | 75 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/06_neural_networks_keras.ipynb) |
| 07 | Convolutional neural networks | Ch. 14 (+15) | 75 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/07_cnns.ipynb) |
| 08 | ML in practice and in research | Ch. 2, 19 + extras | 60 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/08_ml_in_practice.ipynb) |

Interactive slides for each session are in [`slides/`](slides/): open them in any browser. Full plan: [`docs/COURSE_PLAN.md`](docs/COURSE_PLAN.md).

## 🚀 Students: start here
1. Read the **[Student quickstart](docs/STUDENT_QUICKSTART.md)** (5 minutes).
2. Open **Session 00** with the badge above and work through it before Session 1.
3. Ask anything in the **[Discussions](../../discussions)** tab.

## 🧰 How the pieces fit together

```
            ┌──────────────────────────┐
            │  GitHub (this repository) │  ← single source of truth: notebooks, slides, data helpers
            └────────────┬─────────────┘
       "Open in Colab"   │    pip install from GitHub
                         ▼
            ┌──────────────────────────┐
            │  Google Colab (browser)   │  ← students run code; free CPU/GPU; nothing to install
            └────────────┬─────────────┘
       File → Save a copy│in Drive
                         ▼
            ┌──────────────────────────┐
            │  Student's Google Drive   │  ← each student's own working copy and answers
            └──────────────────────────┘
   GitHub Discussions = Q&A forum · GitHub Actions = every notebook auto-tested on each change
```

* **`cardioml`** is a small helper package in this repo. It provides the data and the ECG plots.
* **Notebooks are fully worked:** students run each cell with Shift + Enter and read the explanation. There is nothing to fill in.
* **Data:** notebooks use a **synthetic, EchoNext-shaped dataset** by default, so they work for everyone immediately. Students with PhysioNet access can switch to the real EchoNext-Mini data (see [`docs/DATA_ACCESS.md`](docs/DATA_ACCESS.md)).
* **Extra visual learning tools:** [`docs/LEARNING_TOOLS.md`](docs/LEARNING_TOOLS.md).

## 📁 Repository layout
```
notebooks/   fully worked student notebooks
slides/      interactive HTML deck per session          docs/       guides for students & instructors
cardioml/    helper package (data, plots, checks) tools/      scripts to (re)build notebooks
data/        download instructions only - real patient data is NEVER committed
```

## 👩‍🏫 Instructors
See the **[Instructor guide](docs/INSTRUCTOR_GUIDE.md)** for publishing, updating and running the course.

---
⚠️ The synthetic data is computer-generated for teaching. It must not be used to draw clinical conclusions.
