"""Shared input validation for the LightGBM modification layer.

Everything here is pure NumPy. No LightGBM import, no model fitting.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def as_1d_float_array(values, name: str) -> np.ndarray:
    """Return ``values`` as a non-empty, finite, 1-D float64 array (a copy).

    Raises ValueError for scalars, 2-D input (including ``(n, 1)``, which is
    rejected rather than silently flattened so transposed/multiclass-shaped
    input is caught), empty input, non-numeric input, and NaN/inf values.
    """
    arr = np.asarray(values)
    if arr.dtype == bool or arr.dtype == object:
        raise ValueError(f"{name} must be a numeric 1-D array, got dtype {arr.dtype}")
    try:
        arr = arr.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric 1-D array: {exc}") from exc
    if arr.ndim != 1:
        raise ValueError(
            f"{name} must be 1-D, got shape {arr.shape}; "
            "flatten explicitly if a column vector was intended"
        )
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values (no NaN/inf)")
    return arr


def validate_sample_weight(sample_weight, n_samples: int) -> np.ndarray:
    """Return per-sample weights as a float64 array of length ``n_samples``.

    ``None`` means all ones. A scalar is broadcast. Weights must be finite
    and non-negative; zero is allowed and means the row contributes nothing
    (e.g. an excluded label tier).
    """
    if sample_weight is None:
        return np.ones(n_samples, dtype=np.float64)
    arr = np.asarray(sample_weight)
    if arr.ndim == 0:
        weight = float(arr) if arr.dtype != bool else None
        if weight is None or not np.isfinite(weight) or weight < 0:
            raise ValueError(f"sample_weight scalar must be finite and >= 0, got {sample_weight!r}")
        return np.full(n_samples, weight, dtype=np.float64)
    weight = as_1d_float_array(sample_weight, "sample_weight")
    if weight.shape[0] != n_samples:
        raise ValueError(
            f"sample_weight has length {weight.shape[0]}, expected {n_samples}"
        )
    if np.any(weight < 0):
        raise ValueError("sample_weight must be non-negative")
    return weight


def validate_feature_names(feature_names: Sequence[str]) -> list[str]:
    """Return feature names as a list, rejecting empties and duplicates."""
    if isinstance(feature_names, str):
        raise ValueError("feature_names must be a sequence of names, not a single string")
    names = list(feature_names)
    if not names:
        raise ValueError("feature_names must be non-empty")
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError(f"feature names must be non-empty strings, got {name!r}")
    seen: set[str] = set()
    duplicates: list[str] = []
    for name in names:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise ValueError(f"duplicate feature names: {duplicates}")
    return names
