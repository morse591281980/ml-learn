"""Synthetic, EchoNext-shaped teaching data.

Everything here is FAKE. It imitates the *structure* of the EchoNext-Mini
dataset (12-lead, 10 s, 250 Hz ECGs + 7 tabular ECG features + echo-derived
labels) so that every notebook runs before students have PhysioNet access.

The relationships between features, waveforms and labels are deliberately
built so that machine learning *works* on this data (a model can reach a
realistic AUROC of ~0.75-0.85) - but no clinical conclusion should ever be
drawn from it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FS = 250            # sampling rate (Hz), same as EchoNext
SECONDS = 10
N_SAMPLES = FS * SECONDS
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

LABELS = [
    "lvef_lte_45_flag",
    "lvwt_gte_13_flag",
    "aortic_stenosis_moderate_or_greater_flag",
    "mitral_regurgitation_moderate_or_greater_flag",
    "pasp_gte_45_flag",
    "shd_moderate_or_greater_flag",   # composite: any of the above
]
TABULAR_FEATURES = [
    "sex", "ventricular_rate", "atrial_rate", "pr_interval",
    "qrs_duration", "qt_corrected", "age_at_ecg",
]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_cohort(n_patients: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic cohort table: one row per ECG, several ECGs per patient."""
    rng = np.random.default_rng(seed)

    # ---- patient level ---------------------------------------------------
    pid = np.arange(1, n_patients + 1)
    age = np.clip(rng.normal(62, 15, n_patients), 18, 90)
    sex = rng.binomial(1, 0.52, n_patients)                      # 1 = male
    setting = rng.choice(["outpatient", "inpatient", "emergency"], n_patients, p=[0.55, 0.30, 0.15])
    # hidden cardiac "burden" drives most disease; older + male + inpatient -> higher
    burden = (0.045 * (age - 62) + 0.35 * sex + 0.5 * (setting == "inpatient")
              + 0.3 * (setting == "emergency") + rng.normal(0, 1, n_patients))

    lvef = np.clip(62 - 9 * _sigmoid(2 * (burden - 0.8)) * 3 + rng.normal(0, 6, n_patients), 10, 75)
    lvwt = np.clip(10 + 0.9 * burden + 0.8 * sex + rng.normal(0, 1.6, n_patients), 6, 22)
    p_as = _sigmoid(-3.2 + 0.06 * (age - 62) + 0.4 * burden)
    p_mr = _sigmoid(-2.8 + 0.6 * burden + 0.04 * (55 - lvef))
    aos = rng.binomial(1, p_as)
    mr = rng.binomial(1, p_mr)
    pasp = np.clip(30 + 4 * burden + 8 * mr + 0.25 * (55 - lvef) + rng.normal(0, 7, n_patients), 15, 90)
    af = rng.binomial(1, _sigmoid(-2.6 + 0.05 * (age - 62) + 0.5 * mr + 0.4 * burden))

    patients = pd.DataFrame({
        "patient_id": pid, "base_age": age, "sex": sex, "location_setting": setting,
        "lvef": lvef.round(0), "lvwt_mm": lvwt.round(1), "pasp_mmhg": pasp.round(0),
        "aortic_stenosis_moderate_or_greater_flag": aos,
        "mitral_regurgitation_moderate_or_greater_flag": mr,
        "atrial_fibrillation": af,
    })

    # ---- ECG level (1-4 ECGs per patient) ----------------------------------
    n_ecg = rng.choice([1, 1, 1, 2, 2, 3, 4], n_patients)
    df = patients.loc[patients.index.repeat(n_ecg)].reset_index(drop=True)
    df["ecg_seq"] = df.groupby("patient_id").cumcount()
    df["age_at_ecg"] = np.clip(df["base_age"] - 0.7 * (df.groupby("patient_id")["ecg_seq"].transform("max") - df["ecg_seq"]), 18, 90).round(0)
    m = len(df)
    lvef_e, lvwt_e, af_e = df["lvef"].to_numpy(), df["lvwt_mm"].to_numpy(), df["atrial_fibrillation"].to_numpy()

    vr = np.clip(68 + 0.18 * (55 - lvef_e) + 18 * af_e + rng.normal(0, 13, m), 38, 170)
    qrs = np.clip(92 + 0.45 * (55 - lvef_e) + 1.2 * (lvwt_e - 10) + 6 * df["sex"] + rng.normal(0, 16, m), 60, 190)
    qtc = np.clip(425 + 0.6 * (qrs - 90) + 10 * (1 - df["sex"]) + rng.normal(0, 18, m), 360, 560)
    pr = np.clip(160 + 0.6 * (df["age_at_ecg"] - 62) + rng.normal(0, 20, m), 100, 300)
    ar = vr + rng.normal(0, 3, m)
    pr = np.where(af_e == 1, np.nan, pr)            # no P waves in AF -> missing
    ar = np.where(af_e == 1, np.nan, ar)
    # a few random missing values (real data is messy)
    pr[rng.random(m) < 0.03] = np.nan

    df["ventricular_rate"] = vr.round(0)
    df["atrial_rate"] = np.round(ar, 0)
    df["pr_interval"] = np.round(pr, 0)
    df["qrs_duration"] = qrs.round(0)
    df["qt_corrected"] = qtc.round(0)

    # ---- labels (echo-derived) ---------------------------------------------
    df["lvef_lte_45_flag"] = (df["lvef"] <= 45).astype(int)
    df["lvwt_gte_13_flag"] = (df["lvwt_mm"] >= 13).astype(int)
    df["pasp_gte_45_flag"] = (df["pasp_mmhg"] >= 45).astype(int)
    df["shd_moderate_or_greater_flag"] = df[LABELS[:-1]].max(axis=1).astype(int)

    # ---- split by PATIENT (val/test keep only the latest ECG) ---------------
    split_of_patient = rng.choice(["train", "val", "test"], n_patients, p=[0.7, 0.15, 0.15])
    df["split"] = split_of_patient[df["patient_id"].to_numpy() - 1]
    latest = df["ecg_seq"] == df.groupby("patient_id")["ecg_seq"].transform("max")
    df = df[(df["split"] == "train") | latest].reset_index(drop=True)
    df.insert(0, "ecg_id", np.arange(100000, 100000 + len(df)))
    df["most_recent_ecg"] = (df["ecg_seq"] == df.groupby("patient_id")["ecg_seq"].transform("max")).astype(int)

    cols = (["ecg_id", "patient_id", "split", "most_recent_ecg", "location_setting"] + TABULAR_FEATURES
            + ["atrial_fibrillation", "lvef", "lvwt_mm", "pasp_mmhg"] + LABELS)
    return df[cols]


# ---------------------------------------------------------------------------
# Waveforms
# ---------------------------------------------------------------------------
# per-lead amplitude multipliers for P, R, S, T (rough, textbook-like shapes)
_P = np.array([0.10, 0.15, 0.06, -0.12, 0.04, 0.10, 0.05, 0.07, 0.08, 0.09, 0.09, 0.08])
_R = np.array([0.70, 1.10, 0.45, -0.80, 0.35, 0.75, 0.25, 0.55, 0.90, 1.40, 1.30, 1.00])
_S = np.array([-0.15, -0.20, -0.25, 0.05, -0.20, -0.20, -0.90, -1.40, -0.90, -0.45, -0.25, -0.15])
_T = np.array([0.20, 0.30, 0.12, -0.25, 0.10, 0.20, -0.05, 0.25, 0.35, 0.35, 0.30, 0.25])
_LATERAL = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1], dtype=float)   # I, aVL, V5, V6


def _gauss(t, mu, sigma):
    return np.exp(-0.5 * ((t - mu) / sigma) ** 2)


def synth_ecg(row: pd.Series | dict, seed: int | None = None) -> np.ndarray:
    """Generate one synthetic 12-lead ECG (shape 2500 x 12, millivolts) for a cohort row."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_SAMPLES) / FS
    hr = float(row["ventricular_rate"])
    qrs_w = float(row["qrs_duration"]) / 1000.0
    af = int(row.get("atrial_fibrillation", 0))
    lvh = float(row.get("lvwt_mm", 10)) >= 13
    low_ef = float(row.get("lvef", 60)) <= 45

    r_gain = _R * (1 + 0.6 * lvh * _LATERAL)
    s_gain = _S * (1 + 0.6 * lvh * np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0]))
    t_gain = _T * (0.55 if low_ef else 1.0) * (np.where(_LATERAL > 0, -0.6, 1.0) if lvh else 1.0)
    if low_ef:
        r_gain = r_gain * 0.8

    # beat times (irregular in AF)
    rr_mean = 60.0 / hr
    beats, tb = [], rng.uniform(0.1, rr_mean)
    while tb < SECONDS + 0.5:
        beats.append(tb)
        tb += rr_mean * (rng.uniform(0.7, 1.3) if af else rng.normal(1, 0.03))
    sig = np.zeros((N_SAMPLES, 12))
    pr = 0.16 if af else (float(row["pr_interval"]) / 1000.0 if not pd.isna(row["pr_interval"]) else 0.16)
    for b in beats:
        if not af:
            sig += np.outer(_gauss(t, b - pr, 0.025), _P)
        sig += np.outer(_gauss(t, b - qrs_w * 0.30, qrs_w * 0.10), _S * 0.3)     # q
        sig += np.outer(_gauss(t, b, qrs_w * 0.16), r_gain)                       # R
        sig += np.outer(_gauss(t, b + qrs_w * 0.38, qrs_w * 0.14), s_gain)       # S
        sig += np.outer(_gauss(t, b + 0.28 * np.sqrt(rr_mean), 0.06), t_gain)    # T
    if af:  # fibrillatory baseline
        sig += 0.03 * np.sin(2 * np.pi * rng.uniform(5, 7) * t + rng.uniform(0, 6, 12)[None, :].T).T
    wander = 0.08 * np.sin(2 * np.pi * rng.uniform(0.15, 0.4) * t + rng.uniform(0, 6))
    sig += wander[:, None] * rng.uniform(0.5, 1.5, 12)
    sig += rng.normal(0, 0.015, sig.shape)
    return sig.astype(np.float32)


def synth_waveforms(df: pd.DataFrame) -> np.ndarray:
    """Waveforms for every row of ``df`` (shape N x 2500 x 12). Deterministic per ecg_id."""
    return np.stack([synth_ecg(r, seed=int(r["ecg_id"])) for _, r in df.iterrows()])


if __name__ == "__main__":
    from pathlib import Path
    out = Path(__file__).parent / "data_files" / "synthetic_cohort.csv"
    cohort = make_cohort()
    cohort.to_csv(out, index=False)
    print(out, cohort.shape)
    print(cohort[LABELS].mean().round(3))
    print(cohort["split"].value_counts())
