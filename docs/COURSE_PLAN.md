# Course plan

**Audience:** medical specialists doing a PhD in ECG and echocardiography, with little programming or maths background.
**Goal:** understand and apply core ML concepts well enough to run, read and critically report ML studies in their own research.
**Reference:** Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, 3rd ed. The book sets the syllabus, and the cardiology examples make the ideas concrete.
**Format:** 8 sessions, 10 hours, plus a 1-hour Session 00 at home.

| # | Session | Book | Time | ML content (core) | Cardiology example |
|---|---|---|---|---|---|
| 00 | Setup & Python primer | – | 60 min (home) | Colab, Python, NumPy, pandas | ECG as an array; cohort table |
| 01 | Your first ML model | Ch. 1 | 60 min | Model-based learning (linear regression), instance-based (k-NN), hyperparameters, overfitting/underfitting, regularisation, test/validation, data mismatch, types of ML | LVEF from QRS duration |
| 02 | An end-to-end project | Ch. 2 | 75 min | Framing, split, explore, prepare (pipelines), train, cross-validation, grid search | Predicting an echo finding from ECG features |
| 03 | Classification | Ch. 3 | 75 min | Confusion matrix, precision/recall (PPV/sensitivity), threshold, ROC/AUC, multilabel | LVEF ≤ 45%; several echo findings at once |
| 04 | How models are trained | Ch. 4 | 75 min | Linear/logistic regression, gradient descent, learning curves, regularisation | LVEF as a number vs. as a category |
| 05 | Trees, ensembles & unsupervised | Ch. 6, 7 (+8, 9) | 90 min | Decision trees, random forests, boosting, PCA, k-means | Guideline-like trees; patient phenotypes |
| 06 | Neural networks with Keras | Ch. 10 (+11) | 75 min | MLP, backprop, Keras API, callbacks, dropout, batch norm | MLP on ECG features |
| 07 | CNNs | Ch. 14 (+15) | 75 min | Convolution, pooling, architectures, transfer learning, 1D CNN | Raw 12-lead waveforms; echo frames |
| 08 | ML in practice & research | Ch. 2, 19 + extras | 60 min | Leakage, external validation, calibration, interpretability, reporting | Dissecting a published AI-ECG paper |

**Left out on purpose:** SVM details (Ch. 5), TensorFlow internals (Ch. 12–13), NLP/transformers (Ch. 16), generative models (Ch. 17), reinforcement learning (Ch. 18).

**Materials per session:** interactive HTML slide deck (visual-first) · fully worked Colab notebook (run and read, nothing to fill in) · one-page cheat sheet · reading (book chapter + optional cardiology paper).

## Build status
| Item | Status |
|---|---|
| Repository, helper package, synthetic data, CI, docs | ✅ done |
| Session 00 notebook (fully worked) | ✅ complete |
| Session 01 notebook (fully worked, follows Ch. 1 code) | ✅ done |
| Sessions 02–08 notebooks | 🟡 structure + working warm-up demo; full content in build phase |
| Session 01 slides (interactive HTML) | ✅ done |
| Slides 02–08, cheat sheets | ⏳ build phase, session by session |
