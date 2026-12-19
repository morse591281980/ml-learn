"""Plotting helpers used across the course (consistent look in every notebook)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .synth import FS, LEADS

BLUE, RED, GREY, GREEN = "#2a6fdb", "#d64545", "#8a8f98", "#2e9e6a"


def plot_12lead(wave: np.ndarray, fs: int = FS, title: str | None = None, seconds: float = 10.0):
    """Plot a 12-lead ECG (array of shape samples x 12) on ECG-paper-like grid."""
    wave = np.asarray(wave).squeeze()
    n = int(seconds * fs)
    t = np.arange(n) / fs
    fig, axes = plt.subplots(6, 2, figsize=(14, 9), sharex=True)
    for i, ax in enumerate(axes.T.flatten()):
        ax.plot(t, wave[:n, i], color="black", lw=0.8)
        ax.set_ylabel(LEADS[i], rotation=0, ha="right", va="center", fontsize=11, fontweight="bold")
        ax.set_xticks(np.arange(0, seconds + 0.01, 0.2), minor=True)
        ax.set_yticks(np.arange(-2, 2.01, 0.5))
        ax.set_ylim(-1.8, 2.0)
        ax.grid(which="both", color="#f2b8b8", lw=0.5)
        ax.tick_params(which="both", labelleft=False, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_lead(wave: np.ndarray, lead: str = "II", fs: int = FS, seconds: float = 10.0, ax=None, **kw):
    """Plot a single lead."""
    wave = np.asarray(wave).squeeze()
    i = LEADS.index(lead)
    n = int(seconds * fs)
    ax = ax or plt.subplots(figsize=(12, 2.5))[1]
    ax.plot(np.arange(n) / fs, wave[:n, i], color=kw.pop("color", "black"), lw=kw.pop("lw", 0.9), **kw)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(f"lead {lead} (mV)")
    ax.grid(color="#f2b8b8", lw=0.5)
    return ax


def plot_confusion_clinical(y_true, y_pred, labels=("No disease", "Disease"), ax=None):
    """Confusion matrix annotated with the clinical names of each metric."""
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m = np.array([[tn, fp], [fn, tp]])
    ax = ax or plt.subplots(figsize=(5.5, 4.5))[1]
    ax.imshow([[0, 1], [1, 0]], cmap="RdYlGn_r", alpha=0.25, vmin=-1, vmax=2)
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{names[i][j]}\n{m[i, j]}", ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1], [f"Predicted\n{labels[0]}", f"Predicted\n{labels[1]}"])
    ax.set_yticks([0, 1], [f"Actual\n{labels[0]}", f"Actual\n{labels[1]}"])
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    ax.set_title(f"Sensitivity (recall) {sens:.2f} | Specificity {spec:.2f}\n"
                 f"PPV (precision) {ppv:.2f} | NPV {npv:.2f}", fontsize=11)
    return ax


def plot_roc(y_true, scores, label="model", ax=None, color=BLUE):
    """ROC curve with AUROC in the legend."""
    from sklearn.metrics import roc_auc_score, roc_curve
    fpr, tpr, _ = roc_curve(y_true, scores)
    ax = ax or plt.subplots(figsize=(5, 5))[1]
    ax.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUROC = {roc_auc_score(y_true, scores):.3f})")
    ax.plot([0, 1], [0, 1], "--", color=GREY, label="coin flip (0.5)")
    ax.set_xlabel("1 - specificity (false positive rate)")
    ax.set_ylabel("Sensitivity (true positive rate)")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    return ax
