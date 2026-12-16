"""Shared conventions for the processed-feature transforms (unit P8).

Conventions deliberately mirror unit N4
(``code/feature-engineering``) so the two packages compose:

* Units are explicit in variable and feature names: circumferences and
  height in cm, weight in kg, age in years, volumes in cm^3.
* Missing propagation: an input that is ``None``, NaN, or infinite, an
  absent source-variable key, or a non-positive value where the formula
  divides by it, takes its logarithm, or treats it as a physical
  length/weight makes the affected feature ``None``. Nothing is ever
  imputed.
* Type errors still raise: a non-numeric input (string, bool, arbitrary
  object) raises ``TypeError``. Callers hand over cleaned numeric values
  (status-0 values only, per ``contract.py``); this package does not
  read ``__status`` columns and does not decide usability. NumPy scalars
  are accepted via ``numbers.Real`` without importing NumPy.
* All logarithms are natural (``ln``).
* Sex is read from ``sex_recorded``; only ``male``/``female`` (plus
  ``m``/``f``/``man``/``woman``) name a reference group. Missing,
  ``intersex_or_other``, ``unknown``, and any other label are *not*
  guessed into a group; see the fallback rules in
  :mod:`bodyfat_processed_features.standardizer`.

This package is pure standard library: no model connection, no training,
no I/O, no external dependencies. It does not import unit N4; the few
shared constants (circumference vocabulary, segment proportions) are
copied so this package stays disjoint and independently testable.
"""

from __future__ import annotations

import math
import numbers
from typing import Mapping, Optional

Value = Optional[float]
Row = Mapping[str, object]

__all__ = [
    "Value",
    "Row",
    "CIRCUMFERENCES",
    "HEIGHT",
    "WEIGHT",
    "AGE",
    "SEX",
    "is_missing",
    "as_float",
    "positive",
    "normalize_sex",
]

# Short site name -> contract circumference variable (cm). Same
# vocabulary as N4 ``variables.CIRCUMFERENCES``; bust/underbust are
# excluded because the breast model is kept separate.
CIRCUMFERENCES: dict[str, str] = {
    "neck": "neck_circ_cm",
    "shoulder": "shoulder_circ_cm",
    "chest": "chest_circ_cm",
    "waist": "waist_circ_cm",
    "abdomen": "abdomen_circ_cm",
    "hip": "hip_buttock_circ_cm",
    "upper_arm": "upper_arm_circ_cm",
    "forearm": "forearm_circ_cm",
    "wrist": "wrist_circ_cm",
    "thigh": "thigh_circ_cm",
    "knee": "knee_circ_cm",
    "calf": "calf_circ_cm",
    "ankle": "ankle_circ_cm",
    "head": "head_circ_cm",
}

HEIGHT = "height_cm"
WEIGHT = "weight_kg"
AGE = "age_years"
SEX = "sex_recorded"


def is_missing(value: object) -> bool:
    """True for ``None`` and NaN (the two missing spellings accepted)."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def as_float(name: str, value: object) -> Value:
    """Coerce a numeric input to float; ``None`` if missing/non-finite.

    Raises ``TypeError`` for bools and non-numeric values.
    """
    if is_missing(value):
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name} must be a number or None, got {type(value).__name__}"
        )
    result = float(value)  # type: ignore[arg-type]
    if not math.isfinite(result):
        return None
    return result


def positive(name: str, value: object) -> Value:
    """Float value if present and > 0, else ``None``."""
    result = as_float(name, value)
    if result is None or result <= 0.0:
        return None
    return result


def normalize_sex(sex: object) -> Optional[str]:
    """Return ``'male'``/``'female'`` or ``None`` (no reference group).

    Accepts the contract.py ``sex_recorded`` vocabulary values ``male``
    and ``female`` (plus ``m``/``f``/``man``/``woman``),
    case-insensitively. Missing, ``intersex_or_other``, ``unknown``, and
    any other label return ``None``. A non-string, non-missing value
    raises ``TypeError``.
    """
    if is_missing(sex):
        return None
    if not isinstance(sex, str):
        raise TypeError(f"sex must be a string or None, got {type(sex).__name__}")
    label = sex.strip().lower()
    if label in ("male", "m", "man"):
        return "male"
    if label in ("female", "f", "woman"):
        return "female"
    return None
