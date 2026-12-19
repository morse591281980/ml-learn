# Course plan

**Goal:** understand and apply the core ideas of machine learning, well enough to run, read and judge ML work.
**Reference:** Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, 3rd ed. Each session follows a chapter of the book, with the book's examples and datasets.
**Format:** 8 sessions, 10 hours, plus a 1-hour Session 00 at home.

| # | Session | Book | Time | Core content | Book's data |
|---|---|---|---|---|---|
| 00 | Setup & Python primer | – | 60 min (home) | Colab, Python, NumPy, pandas, plotting | life satisfaction vs. GDP |
| 01 | The ML landscape | Ch. 1 | 60 min | Model-based (linear regression) vs. instance-based (k-NN), parameters, cost, hyperparameters, non-representative data, overfitting/underfitting, regularisation, testing and validation, data mismatch, types of ML | life satisfaction vs. GDP |
| 02 | An end-to-end project | Ch. 2 | 75 min | Framing, test set, exploration, data preparation and pipelines, training, cross-validation, grid search | California housing |
| 03 | Classification | Ch. 3 | 75 min | Binary classifiers, confusion matrix, precision/recall, ROC, multiclass and multilabel | MNIST |
| 04 | Training models | Ch. 4 | 75 min | Normal equation, gradient descent, polynomial regression, learning curves, regularisation, logistic and softmax regression | generated data, iris |
| 05 | Trees, ensembles & unsupervised | Ch. 6, 7 (+8, 9) | 90 min | Decision trees, random forests, boosting, PCA, k-means | iris, moons, MNIST |
| 06 | Neural networks with Keras | Ch. 10 (+11) | 75 min | MLPs, backpropagation, Keras APIs, callbacks, training techniques | Fashion MNIST, California housing |
| 07 | CNNs | Ch. 14 (+15) | 75 min | Convolution, pooling, architectures, pretrained models, transfer learning, 1D convolutions | Fashion MNIST, flowers |
| 08 | ML in practice | Ch. 2, 19 (selected) | 60 min | Saving and serving models, monitoring, data leakage, the project checklist | earlier models |

**Chapters left out:** 5 (SVMs), 12–13 (custom TensorFlow), 16 (NLP), 17 (autoencoders, GANs, diffusion), 18 (reinforcement learning). They are outside the scope of the participants' planned work.

**Materials per session:** interactive HTML slide deck · fully worked Colab notebook following the chapter's code · reading (the chapter).

## Build status
| Item | Status |
|---|---|
| Repository, CI, docs | ✅ done |
| Session 00 notebook | ✅ done |
| Session 01 notebook and slides | ✅ done |
| Sessions 02–08 | 🟡 structure in place; built one session at a time |
