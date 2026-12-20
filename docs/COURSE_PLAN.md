# Course plan

**Goal:** understand and apply the core ideas of machine learning, well enough to run, read and judge ML work.
**Reference:** Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, 2nd ed. (2019). Each session follows chapters of the book, with the book's examples and datasets.
**Format:** 8 sessions, 10 hours, plus a 1-hour Session 00 at home.

| # | Session | Book | Time | Core content | Book's data |
|---|---|---|---|---|---|
| 00 | Setup & Python primer | – | 60 min (home) | Colab, Python, NumPy, pandas, plotting | life satisfaction vs. GDP |
| 01 | The ML landscape and classification | Ch. 1 (selected), Ch. 3 | 90 min | Part 1 (Ch. 1), all with used-car prices: supervised learning, unsupervised learning (bacteria clustering), model-based vs instance-based, the RMSE cost, underfitting, overfitting, regularisation, testing and validating, hyperparameter tuning (holdout validation). Part 2 (Ch. 3): binary classification of breast tumours, cross-validation, confusion matrix, precision/recall/F1, the trade-off, PR and ROC curves, multiclass (OvR, OvO) and error analysis with wines. Every formula is stepped through on the slides. 16 slides | used cars (simulated), Breast Cancer Wisconsin, Wine |
| 02 | An end-to-end project | Ch. 2 | 75 min | Framing, test set, exploration, data preparation and pipelines, training, cross-validation, grid search | California housing |
| 03 | Training models | Ch. 4 | 75 min | Normal equation, gradient descent, polynomial regression, learning curves, regularisation, logistic and softmax regression | generated data, iris |
| 04 | Decision trees and ensembles | Ch. 6, 7 | 75 min | Decision trees, CART, voting, bagging, random forests, feature importance, boosting | iris, moons |
| 05 | Dimensionality reduction and unsupervised | Ch. 8, 9 | 75 min | Curse of dimensionality, PCA, k-means, DBSCAN, Gaussian mixtures, anomaly detection | MNIST, generated data |
| 06 | Neural networks with Keras | Ch. 10 (+11) | 75 min | MLPs, backpropagation, Keras APIs, callbacks, training techniques | Fashion MNIST, California housing |
| 07 | CNNs | Ch. 14 (+15) | 75 min | Convolution, pooling, architectures, pretrained models, transfer learning, 1D convolutions | Fashion MNIST, flowers |
| 08 | ML in practice | Ch. 2, 19 (selected) | 60 min | Saving and serving models, monitoring, data leakage, the project checklist | earlier models |

**Left out of Chapter 1:** main challenges from bad data (insufficient, non-representative, poor-quality data, irrelevant features) and data mismatch. Students can read them in the book.
**Chapters left out:** 5 (SVMs), 12–13 (custom TensorFlow), 16 (NLP), 17 (autoencoders, GANs), 18 (reinforcement learning). They are outside the scope of the participants' planned work.

**Materials per session:** interactive HTML slide deck · fully worked Colab notebook following the chapter's code · reading (the chapter).

## Build status
| Item | Status |
|---|---|
| Repository, CI, docs | ✅ done |
| Session 00 notebook | ✅ done |
| Session 01 notebook and slides (Chapters 1 and 3, 2nd edition) | ✅ done |
| Sessions 02–08 | 🟡 structure in place; built one session at a time |
