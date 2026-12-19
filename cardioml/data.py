"""Data loading for the course.

Two sources, same interface:

* ``source="synthetic"`` (default) - fake EchoNext-shaped data shipped with this
  package. Works immediately, for everyone, everywhere.
* ``source="echonext"`` - the real EchoNext-Mini dataset from PhysioNet
  (https://physionet.org/content/echonext/). Requires each student's own
  credentialed PhysioNet account. NEVER commit the real data to GitHub.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .synth import LABELS, TABULAR_FEATURES, synth_waveforms

_HERE = Path(__file__).parent


def load_cohort(source: str = "synthetic", data_dir: str | Path | None = None) -> pd.DataFrame:
    """Return the cohort table (one row per ECG, with features, echo values and labels)."""
    if source == "synthetic":
        return pd.read_csv(_HERE / "data_files" / "synthetic_cohort.csv")
    if source == "echonext":
        path = Path(data_dir or "echonext") / "EchoNext_metadata_100k.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Download EchoNext-Mini from PhysioNet with your own "
                "credentialed account (see docs/DATA_ACCESS.md), or use source='synthetic'.")
        return pd.read_csv(path)
    raise ValueError("source must be 'synthetic' or 'echonext'")


def load_waveforms(cohort: pd.DataFrame | None = None, source: str = "synthetic", split: str | None = None,
                   data_dir: str | Path | None = None, mmap: bool = True) -> np.ndarray:
    """Return ECG waveforms as an array of shape (N, 2500, 12).

    synthetic: waveforms are generated for the rows of ``cohort`` (keep it small,
    a few thousand rows at most; generation takes ~1 s per 300 ECGs).
    echonext:  loads ``EchoNext_<split>_waveforms.npy`` memory-mapped (the full
    file is several GB - memory mapping reads only what you index).
    """
    if source == "synthetic":
        if cohort is None:
            raise ValueError("Pass the cohort rows you want waveforms for, e.g. cohort.head(500)")
        return synth_waveforms(cohort)
    if source == "echonext":
        if split is None:
            raise ValueError("Pass split='train', 'val' or 'test'")
        arr = np.load(Path(data_dir or "echonext") / f"EchoNext_{split}_waveforms.npy",
                      mmap_mode="r" if mmap else None)
        return arr[:, 0] if arr.ndim == 4 else arr       # (N,1,2500,12) -> (N,2500,12)
    raise ValueError("source must be 'synthetic' or 'echonext'")


__all__ = ["load_cohort", "load_waveforms", "LABELS", "TABULAR_FEATURES"]
