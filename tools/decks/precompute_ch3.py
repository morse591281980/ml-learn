"""Precompute the MNIST results shown in the Session 1 deck (Chapter 3 slides).

    python tools/decks/precompute_ch3.py        # ~20-30 min on a laptop

Writes tools/decks/01_deckdata_ch3.json. Then run build_decks.py.
Follows the book's Chapter 3 code; the deck shows these numbers, which may differ
slightly from the book's because of library versions.
"""
import base64, json, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, precision_recall_curve, roc_curve, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.base import BaseEstimator
T=time.time()
def log(*a): print(f"[{time.time()-T:6.0f}s]",*a,flush=True)
from sklearn.datasets import fetch_openml
mnist=fetch_openml("mnist_784",version=1,as_frame=False)
X,y=mnist["data"].astype(np.uint8),mnist["target"].astype(np.uint8)
X_train,X_test,y_train,y_test=X[:60000],X[60000:],y[:60000],y[60000:]
y_train_5=(y_train==5); some=X[0]
OUT={"labels":[int(v) for v in y[:100]]}; IMG={}
def img(i,arr=None):
    a=X_train[i] if arr is None else arr
    k=str(i) if arr is None else i
    IMG[k]=base64.b64encode(np.clip(a,0,255).astype(np.uint8).tobytes()).decode(); return k
for i in range(100): img(i)
sgd=SGDClassifier(random_state=42); sgd.fit(X_train,y_train_5)
OUT["some_pred"]=bool(sgd.predict([some])[0]); OUT["some_score"]=float(sgd.decision_function([some])[0]); log("sgd fit",OUT["some_score"])
OUT["cv_acc"]=cross_val_score(sgd,X_train,y_train_5,cv=3,scoring="accuracy").round(4).tolist(); log("cv",OUT["cv_acc"])
class Never5Classifier(BaseEstimator):
    def fit(self,X,y=None): return self
    def predict(self,X): return np.zeros(len(X),dtype=bool)
OUT["never5"]=cross_val_score(Never5Classifier(),X_train,y_train_5,cv=3,scoring="accuracy").round(4).tolist()
s=cross_val_predict(sgd,X_train,y_train_5,cv=3,method="decision_function"); log("scores")
pred=s>0
OUT["cm5"]=confusion_matrix(y_train_5,pred).tolist()
OUT["prec"]=precision_score(y_train_5,pred); OUT["rec"]=recall_score(y_train_5,pred); OUT["f1"]=f1_score(y_train_5,pred)
p,r,t=precision_recall_curve(y_train_5,s)
t90=float(t[np.argmax(p[:-1]>=0.90)]); OUT["t90"]=t90
OUT["p90"]=precision_score(y_train_5,s>=t90); OUT["r90"]=recall_score(y_train_5,s>=t90)
# threshold grid curves
lo,hi=np.percentile(s,[0.5,99.9]); grid=np.linspace(-50000,45000,191)
pos=y_train_5; P=pos.sum(); N=(~pos).sum()
cur=[]
for g in grid:
    pr=s>=g; tp=(pr&pos).sum(); fp=(pr&~pos).sum()
    cur.append([round(float(g)),round(tp/max(tp+fp,1),4),round(tp/P,4),round(fp/N,5),int(tp),int(fp)])
OUT["curve"]=cur; OUT["P"]=int(P); OUT["N"]=int(N)
fpr,tpr,_=roc_curve(y_train_5,s); OUT["auc_sgd"]=roc_auc_score(y_train_5,s)
idx=np.unique(np.linspace(0,len(fpr)-1,160).astype(int)); OUT["roc_sgd"]=np.c_[fpr[idx],tpr[idx]].round(4).tolist()
# score strip: 40 training digits, mixed
rng=np.random.default_rng(3)
fives=np.where(pos)[0]; others=np.where(~pos)[0]
o_hi=others[np.argsort(-s[others])][:400]  # hard negatives
pick=np.r_[rng.choice(fives,14,replace=False),rng.choice(o_hi,8,replace=False),rng.choice(others,10,replace=False)]
pick=pick[np.argsort(s[pick])]
OUT["strip"]=[[img(int(i)),int(y_train[i]),round(float(s[i]))] for i in pick]
log("binary done")
forest=RandomForestClassifier(random_state=42,n_jobs=2)
pf=cross_val_predict(forest,X_train,y_train_5,cv=3,method="predict_proba")[:,1]; log("forest")
fpr,tpr,_=roc_curve(y_train_5,pf); OUT["auc_rf"]=roc_auc_score(y_train_5,pf)
idx=np.unique(np.linspace(0,len(fpr)-1,160).astype(int)); OUT["roc_rf"]=np.c_[fpr[idx],tpr[idx]].round(4).tolist()
OUT["rf_prec"]=precision_score(y_train_5,pf>=0.5); OUT["rf_rec"]=recall_score(y_train_5,pf>=0.5)
pr_rf=[]
for g in np.linspace(0,1,101):
    pr=pf>=g; tp=(pr&pos).sum(); fp=(pr&~pos).sum(); pr_rf.append([round(tp/max(tp+fp,1),4),round(tp/P,4)])
OUT["pr_rf"]=pr_rf
# multiclass
sgd.fit(X_train,y_train); OUT["mc_pred"]=int(sgd.predict([some])[0]); OUT["mc_scores"]=sgd.decision_function([some])[0].round(1).tolist(); log("mc fit")
OUT["mc_cv"]=cross_val_score(sgd,X_train,y_train,cv=3,scoring="accuracy").round(4).tolist(); log("mc cv",OUT["mc_cv"])
Xs=StandardScaler().fit_transform(X_train.astype(np.float64))
OUT["mc_cv_scaled"]=cross_val_score(sgd,Xs,y_train,cv=3,scoring="accuracy").round(4).tolist(); log("scaled",OUT["mc_cv_scaled"])
yp=cross_val_predict(sgd,Xs,y_train,cv=3); OUT["cm10"]=confusion_matrix(y_train,yp).tolist(); log("cm10")
ex={}
for a in range(10):
    for b in range(10):
        ii=np.where((y_train==a)&(yp==b))[0][:12]; ex[f"{a}{b}"]=[img(int(i)) for i in ii]
OUT["ex"]=ex
# OvO / OvR on 5000 subset with SVC (book)
sub=slice(0,5000)
svc=SVC(decision_function_shape="ovo"); svc.fit(X_train[sub],y_train[sub]); log("svc")
ovr=OneVsRestClassifier(SVC()); ovr.fit(X_train[sub],y_train[sub]); log("ovr")
dd=[]
for j in [0,1,2,3,4,8,11,18]:
    xi=X_test[j]; ovo=svc.decision_function([xi])[0]
    pairs=[(a,b) for a in range(10) for b in range(a+1,10)]
    duels=[[a,b,a if v>0 else b] for (a,b),v in zip(pairs,ovo)]
    dd.append({"img":img(f"t{j}",xi),"y":int(y_test[j]),"duels":duels,"ovr":ovr.decision_function([xi])[0].round(3).tolist(),"pred":int(svc.predict([xi])[0])})
OUT["ovo"]=dd
# multilabel
knn=KNeighborsClassifier(n_jobs=2); yml=np.c_[y_train>=7,y_train%2==1]; knn.fit(X_train,yml)
ml=[]
for j in range(12):
    ml.append([img(f"t{j}",X_test[j]),int(y_test[j])]+[bool(v) for v in knn.predict([X_test[j]])[0]])
OUT["ml"]=ml; log("multilabel")
np.random.seed(42)
noise=np.random.randint(0,100,(len(X_train),784)); Xtm=X_train+noise
noise=np.random.randint(0,100,(len(X_test),784)); Xtem=X_test+noise
knn2=KNeighborsClassifier(n_jobs=2); knn2.fit(Xtm,X_train)
mo=[]
for j in [0,3,7,21,33,52]:
    c=knn2.predict([Xtem[j]])[0]
    mo.append([img(f"n{j}",Xtem[j]),img(f"c{j}",c),img(f"o{j}",X_test[j])])
OUT["mo"]=mo; log("multioutput")
json.dump({"OUT":OUT,"IMG":IMG},open(Path(__file__).with_name("01_deckdata_ch3.json"),"w"),default=float); log("ALL DONE")
