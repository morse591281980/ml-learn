"""Precompute the data shown in the Session 1 deck.

    python tools/decks/precompute_session01.py      # a few seconds

Part 1: the used-car data (data/used_cars.csv, simulated).
Part 2: two real datasets that ship with scikit-learn:
  * Breast Cancer Wisconsin (diagnostic): 569 biopsies, malignant or benign.
  * Wine: chemical analysis of 178 wines from 3 grape cultivars.
Writes tools/decks/01_deckdata.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, SGDClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_predict, cross_val_score, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
r4 = lambda v: round(float(v), 4)
OUT = {}

# ---------------- Part 1: used cars ----------------
cars = pd.read_csv(ROOT / "data" / "used_cars.csv")
cars["age"] = 2025 - cars["model_year"]
cars["premium"] = cars["brand"].isin(["BMW", "Mercedes-Benz"]).astype(int)
cars["automatic"] = (cars["gearbox"] == "automatic").astype(int)
feats = ["km", "age", "premium", "automatic"]
lr = LinearRegression().fit(cars[feats], cars["price_eur"])
OUT["coef"] = {"b": round(lr.intercept_), **{f: float(c) for f, c in zip(feats, lr.coef_)}}
rs = np.random.default_rng(7)
ex = cars.sample(12, random_state=3)
OUT["stepcars"] = ex[["brand", "model_year", "km", "fuel", "gearbox", "price_eur"]].values.tolist()
newc = cars.drop(ex.index).sample(4, random_state=11)
OUT["newcars"] = newc[["brand", "model_year", "km", "fuel", "gearbox", "price_eur"]].values.tolist()
toy = cars[(cars.brand == "Toyota") & (cars.km <= 260000)].sample(32, random_state=5).sort_values("km")
OUT["toyota"] = [[f"{y}, {k:,} km", int(k), int(p)] for y, k, p in toy[["model_year", "km", "price_eur"]].values]

# ---------------- Part 2: breast cancer ----------------
bc = load_breast_cancer()
X, y = bc.data, (bc.target == 0)          # True = malignant
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
F = list(bc.feature_names)
iR, iC = F.index("mean radius"), F.index("mean concave points")
OUT["bc_n"] = [int(len(y)), int(y.sum()), int(len(y_train)), int(y_train.sum())]
OUT["bc_scatter"] = [[r4(a), r4(b), int(c)] for a, b, c in zip(X_train[:, iR], X_train[:, iC], y_train)]
OUT["bc_table"] = [[r4(X_train[i, iR]), r4(X_train[i, F.index("mean texture")]), r4(X_train[i, F.index("mean area")]), r4(X_train[i, iC]), int(y_train[i])] for i in range(6)]
clf = make_pipeline(StandardScaler(), SGDClassifier(random_state=42))
OUT["bc_cv"] = [r4(v) for v in cross_val_score(clf, X_train, y_train, cv=3, scoring="accuracy")]


class NeverMalignant(BaseEstimator):
    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=bool)


OUT["bc_never"] = [r4(v) for v in cross_val_score(NeverMalignant(), X_train, y_train, cv=3, scoring="accuracy")]
s = cross_val_predict(clf, X_train, y_train, cv=3, method="decision_function")
pred = s > 0
OUT["bc_cm"] = confusion_matrix(y_train, pred).tolist()
OUT["bc_prf"] = [r4(precision_score(y_train, pred)), r4(recall_score(y_train, pred)), r4(f1_score(y_train, pred))]
P, N = int(y_train.sum()), int((~y_train).sum())
OUT["bc_PN"] = [P, N]
lo, hi = np.floor(s.min()) - 1, np.ceil(s.max()) + 1
OUT["bc_range"] = [float(lo), float(hi)]
curve = []
for t in np.linspace(lo, hi, 241):
    pr = s >= t; tp = int((pr & y_train).sum()); fp = int((pr & ~y_train).sum())
    curve.append([round(float(t), 3), r4(tp / max(tp + fp, 1)), r4(tp / P), r4(fp / N), tp, fp])
OUT["bc_curve"] = curve
fpr, tpr, _ = roc_curve(y_train, s)
OUT["bc_roc"] = np.c_[fpr, tpr].round(4).tolist(); OUT["bc_auc"] = r4(roc_auc_score(y_train, s))
rf = RandomForestClassifier(random_state=42)
pf = cross_val_predict(rf, X_train, y_train, cv=3, method="predict_proba")[:, 1]
fpr, tpr, _ = roc_curve(y_train, pf)
OUT["rf_roc"] = np.c_[fpr, tpr].round(4).tolist(); OUT["rf_auc"] = r4(roc_auc_score(y_train, pf))
OUT["rf_pr"] = [r4(precision_score(y_train, pf >= .5)), r4(recall_score(y_train, pf >= .5))]
order = np.argsort(s); pick = order[np.linspace(0, len(s) - 1, 200).astype(int)]
rng = np.random.default_rng(1)
near = order[np.abs(s[order]) < 6]
pick = np.unique(np.r_[rng.choice(order, 14, replace=False), rng.choice(near, min(16, len(near)), replace=False)])
pick = pick[np.argsort(s[pick])]
OUT["bc_strip"] = [[r4(X_train[i, iR]), r4(X_train[i, iC]), int(y_train[i]), r4(s[i])] for i in pick]

# ---------------- Part 2: wine (multiclass) ----------------
wn = load_wine()
Xw, yw = wn.data, wn.target
Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(Xw, yw, test_size=0.2, stratify=yw, random_state=42)
WF = list(wn.feature_names)
ia, ifl, ic = WF.index("alcohol"), WF.index("flavanoids"), WF.index("color_intensity")
OUT["wine_n"] = [int(len(yw))] + np.bincount(yw).tolist()
sgd = SGDClassifier(random_state=42)
OUT["wine_cv_raw"] = [r4(v) for v in cross_val_score(sgd, Xw_tr, yw_tr, cv=3, scoring="accuracy")]
sc_sgd = make_pipeline(StandardScaler(), SGDClassifier(random_state=42))
OUT["wine_cv_scaled"] = [r4(v) for v in cross_val_score(sc_sgd, Xw_tr, yw_tr, cv=3, scoring="accuracy")]
OUT["wine_cm_raw"] = confusion_matrix(yw_tr, cross_val_predict(sgd, Xw_tr, yw_tr, cv=3)).tolist()
p_sc = cross_val_predict(sc_sgd, Xw_tr, yw_tr, cv=3)
OUT["wine_cm_scaled"] = confusion_matrix(yw_tr, p_sc).tolist()
p_raw = cross_val_predict(sgd, Xw_tr, yw_tr, cv=3)
ex = {}
for name, pp in [("raw", p_raw), ("scaled", p_sc)]:
    for a in range(3):
        for b in range(3):
            idx = np.where((yw_tr == a) & (pp == b))[0][:8]
            ex[f"{name}{a}{b}"] = [[r4(Xw_tr[i, ia]), r4(Xw_tr[i, ifl]), r4(Xw_tr[i, ic])] for i in idx]
OUT["wine_ex"] = ex
svc = make_pipeline(StandardScaler(), SVC(decision_function_shape="ovo", random_state=42)).fit(Xw_tr, yw_tr)
ovr = make_pipeline(StandardScaler(), OneVsRestClassifier(SVC(random_state=42))).fit(Xw_tr, yw_tr)
demo = []
for j in range(8):
    xi = Xw_te[j:j + 1]; d = svc.decision_function(xi)[0]
    pairs = [(0, 1), (0, 2), (1, 2)]
    demo.append({"f": [r4(xi[0, ia]), r4(xi[0, ifl]), r4(xi[0, ic])], "y": int(yw_te[j]),
                 "duels": [[a, b, a if v > 0 else b] for (a, b), v in zip(pairs, d)],
                 "ovr": [r4(v) for v in ovr.decision_function(xi)[0]], "pred": int(svc.predict(xi)[0])})
OUT["wine_demo"] = demo
OUT["wine_ranges"] = [[r4(Xw[:, k].min()), r4(Xw[:, k].max())] for k in (ia, ifl, ic)]

(HERE / "01_deckdata.json").write_text(json.dumps(OUT, separators=(",", ":")))
for k in ["coef", "bc_n", "bc_cv", "bc_never", "bc_cm", "bc_prf", "bc_range", "bc_auc", "rf_auc", "rf_pr", "wine_n", "wine_cv_raw", "wine_cv_scaled", "wine_cm_raw", "wine_cm_scaled"]:
    print(k, OUT[k])
print("strip", len(OUT["bc_strip"]), [(a[2], a[3]) for a in OUT["bc_strip"]])
print([ (d["y"], d["pred"], d["ovr"]) for d in demo])
