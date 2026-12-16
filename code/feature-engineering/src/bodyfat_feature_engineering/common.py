"""Shared conventions for the pure feature transforms (unit N4).

Conventions applied uniformly by every public function in this package:

* Units are explicit in parameter and feature names: lengths in cm unless
  suffixed ``_mm`` (skinfolds) or ``_m``; weight in kg; age in years;
  areas in cm^2; volumes in cm^3; body-fat estimates in percent.
* Missing propagation: an input that is ``None``, NaN, or infinite makes
  the result ``None``. Nothing is ever imputed. In
  :func:`bodyfat_feature_engineering.registry.compute_features`, an absent
  source-variable key is likewise treated as missing.
* Domain guards: a non-positive value where the formula divides by it,
  takes its logarithm, or treats it as a physical length/weight makes the
  result ``None`` (missing), per the canonical rule in
  ``research/feature-engineering/task-units.md``: "missing if any source
  variable missing or non-positive where division/log is involved".
  Geometrically impossible combinations (e.g. a shell core circumference
  ``C - pi*S_cm <= 0``, or waist <= neck in the Navy equation) also
  return ``None`` rather than raising. This deliberately differs from
  ``code/baselines`` (which raises ``ValueError`` for invalid inputs):
  a feature pipeline needs a missing value, not an exception, per row.
* Type errors still raise: a non-numeric input (string, bool, arbitrary
  object) raises ``TypeError``. Callers must hand over cleaned numeric
  values (status-0 values only, per ``contract.py``); this package does
  not read status columns and does not decide usability.
* No clipping: classical-formula outputs are returned raw and may fall
  outside [0, 100] percent outside their development range.
* All logarithms are natural logarithms (``ln``) unless a classical
  formula specifies log10 (US Navy).
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence, Union

Number = Union[int, float]
Value = Optional[float]
Row = Mapping[str, object]

__all__ = [
    "Number",
    "Value",
    "Row",
    "FeatureSpec",
    "is_missing",
    "as_float",
    "positive",
    "non_negative",
    "get",
    "normalize_sex",
]


@dataclass(frozen=True)
class FeatureSpec:
    """One candidate feature: identity plus a pure row -> value function.

    ``sources`` are contract.py source variable names. ``compute`` reads
    only those variables from the row mapping and returns ``None`` when
    the feature is not computable for that row.
    """

    name: str
    family: str
    formula: str
    unit: str
    sources: tuple[str, ...]
    compute: Callable[[Row], Value]


def is_missing(value: object) -> bool:
    """True for ``None`` and NaN (the two missing spellings accepted)."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def as_float(name: str, value: object) -> Value:
    """Coerce a numeric input to float; ``None`` if missing/non-finite.

    Raises ``TypeError`` for bools and non-numeric values. NumPy scalar
    types register as ``numbers.Real`` and are accepted without importing
    NumPy (this package is pure standard library).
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


def non_negative(name: str, value: object) -> Value:
    """Float value if present and >= 0, else ``None``."""
    result = as_float(name, value)
    if result is None or result < 0.0:
        return None
    return result


def get(row: Row, variable: str) -> object:
    """Source value from a row mapping; absent key means missing."""
    return row.get(variable)


def normalize_sex(sex: object) -> Optional[str]:
    """Return ``'male'``/``'female'`` or ``None``.

    Accepts the contract.py ``sex_recorded`` vocabulary values ``male``
    and ``female`` (plus ``m``/``f``), case-insensitively. Missing,
    ``intersex_or_other``, ``unknown``, and any other label return
    ``None``: sex-specific classical formulas are then missing rather
    than guessed. A non-string, non-missing value raises ``TypeError``.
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


def sum_values(name: str, values: Sequence[object]) -> Value:
    """Sum of non-negative values; ``None`` if any is missing/negative."""
    total = 0.0
    for i, value in enumerate(values):
        item = non_negative(f"{name}[{i}]", value)
        if item is None:
            return None
        total += item
    return total
