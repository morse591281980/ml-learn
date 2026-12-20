# Hands-On Machine Learning: a 10-hour course

A hands-on introduction to machine learning in eight sessions, built on one book:

📖 **Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, 2nd edition (O'Reilly, 2019).**

Each session follows the book's chapters, with the book's own examples and datasets. No prior programming or advanced maths needed. Everything runs in the browser on Google Colab: click a badge below.

---

## 🗓 Sessions

| # | Session | Book | Time | Notebook | Slides |
|---|---|---|---|---|---|
| 00 | Setup & a gentle Python primer *(homework before Session 1)* | – | ~60 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/00_setup_and_python_primer.ipynb) | – |
| 01 | The ML landscape and classification | Ch. 1 (selected), Ch. 3 | 90 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/01_landscape_and_classification.ipynb) | [deck](slides/01_landscape_and_classification.html) |
| 02 | An end-to-end ML project | Ch. 2 | 75 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/02_end_to_end_project.ipynb) | coming |
| 03 | Training models | Ch. 4 | 75 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/03_training_models.ipynb) | coming |
| 04 | Decision trees and ensemble learning | Ch. 6, 7 | 75 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/04_trees_and_ensembles.ipynb) | coming |
| 05 | Dimensionality reduction and unsupervised learning | Ch. 8, 9 | 75 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/05_dimensionality_reduction_unsupervised.ipynb) | coming |
| 06 | Neural networks with Keras | Ch. 10 (+11) | 75 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/06_neural_networks_keras.ipynb) | coming |
| 07 | Convolutional neural networks | Ch. 14 (+15) | 75 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/07_cnns.ipynb) | coming |
| 08 | Machine Learning in practice | Ch. 2, 19 (selected) | 60 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morse591281980/ml-learn/blob/main/notebooks/08_ml_in_practice.ipynb) | coming |

Full plan: [`docs/COURSE_PLAN.md`](docs/COURSE_PLAN.md).

## 🚀 Students: start here
1. Read the **[Student quickstart](docs/STUDENT_QUICKSTART.md)** (5 minutes).
2. Open **Session 00** with the badge above and work through it before Session 1.
3. Ask anything in the **[Discussions](../../discussions)** tab.

## 🧰 How the pieces fit together

```
 GitHub (this repository)  ── notebooks, slides, docs: the single source of truth
        │  "Open in Colab"
        ▼
 Google Colab (browser)    ── runs the code; free; nothing to install
        │  File → Save a copy in Drive
        ▼
 Your Google Drive         ── your own working copy
```

* **Notebooks are fully worked:** run each cell with Shift + Enter and read the explanation. Nothing to fill in.
* **Slides** are interactive web pages: open them in any browser.
* **Data:** mostly the book's datasets. Session 1 uses a simulated used-car table (`data/used_cars.csv`, made by `tools/make_used_cars.py`) and two real datasets that ship with scikit-learn (breast cancer, wine).
* The book's official notebooks, with every code example: [github.com/ageron/handson-ml2](https://github.com/ageron/handson-ml2).
* Extra visual learning tools: [`docs/LEARNING_TOOLS.md`](docs/LEARNING_TOOLS.md).

## 📁 Repository layout
```
notebooks/   fully worked notebooks, one per session
slides/      interactive HTML deck per session
docs/        guides for students and instructors
tools/       scripts that build the notebooks and decks
```

## 👩‍🏫 Instructors
See the **[Instructor guide](docs/INSTRUCTOR_GUIDE.md)**.
