"""Instant feedback for exercises: ``check("exercise_name", your_answer)``.

Gives students a green tick or a hint without revealing the solution.
"""
from __future__ import annotations

import math

import numpy as np

# name -> (validator, hint)
_EXERCISES = {
    # Session 00 - Python primer
    "s00_heart_rate": (lambda a: a == 75, "60 / RR interval in seconds. RR = 0.8 s."),
    "s00_qtc_bazett": (lambda f: math.isclose(f(400, 0.81), 400 / math.sqrt(0.81), rel_tol=1e-6)
                       and math.isclose(f(360, 0.64), 450, rel_tol=1e-6),
                       "QTc = QT / sqrt(RR). Use math.sqrt() and return the value."),
    "s00_tachy": (lambda f: f(120) == "tachycardia" and f(45) == "bradycardia" and f(72) == "normal"
                  and f(100) == "normal" and f(60) == "normal",
                  "Use if / elif / else. Tachycardia: > 100, bradycardia: < 60."),
    "s00_mean_qrs": (lambda a: math.isclose(a, 104.0, rel_tol=1e-6), "np.mean() of the list, or sum()/len()."),
    "s00_n_low_ef": (lambda a: None, ""),   # filled at runtime from the data (see below)
    "s00_mean_age_by_sex": (lambda a: hasattr(a, "index") and len(a) == 2,
                            "cohort.groupby('sex')['age_at_ecg'].mean()"),
}


def _n_low_ef(a):
    from .data import load_cohort
    return int(a) == int(load_cohort()["lvef_lte_45_flag"].sum())


_EXERCISES["s00_n_low_ef"] = (_n_low_ef, "Sum the column lvef_lte_45_flag (1 = EF <= 45%), or filter rows.")


def check(name: str, answer) -> None:
    """Check an exercise answer and print friendly feedback."""
    if name not in _EXERCISES:
        print(f"Unknown exercise '{name}'. Check the spelling in the notebook.")
        return
    validator, hint = _EXERCISES[name]
    try:
        ok = bool(validator(answer))
    except Exception as e:  # noqa: BLE001
        ok = False
        hint = f"Your answer raised an error: {type(e).__name__}: {e}. {hint}"
    if ok:
        print("✅ Correct - well done!")
    else:
        print(f"❌ Not yet. Hint: {hint}")


def register(name: str, validator, hint: str = "") -> None:
    """Instructors: add new exercises from a notebook or module."""
    _EXERCISES[name] = (validator, hint)


__all__ = ["check", "register", "np"]
