"""cardioml - helper package for the course 'Machine Learning for Cardiology PhD Students'.

Quick start (works in Google Colab and locally)::

    from cardioml import load_cohort, load_waveforms, plot_12lead
    cohort = load_cohort()                     # synthetic, EchoNext-shaped
    waves = load_waveforms(cohort.head(5))     # (5, 2500, 12)
    plot_12lead(waves[0])
"""
from .checks import check
from .data import LABELS, TABULAR_FEATURES, load_cohort, load_waveforms
from .plotting import plot_12lead, plot_confusion_clinical, plot_lead, plot_roc
from .synth import FS, LEADS

__version__ = "0.1.1"
__all__ = ["load_cohort", "load_waveforms", "plot_12lead", "plot_lead", "plot_confusion_clinical",
           "plot_roc", "check", "LABELS", "TABULAR_FEATURES", "LEADS", "FS"]
