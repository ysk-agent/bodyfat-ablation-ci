"""Family ``shape_ratio``: circumference ratios, log ratios, differences.

All inputs are circumferences and height in cm; every output is
dimensionless. Missing or non-positive inputs yield ``None``.
"""

from __future__ import annotations

import math

from .common import FeatureSpec, Row, Value, get, positive
from .variables import CIRCUMFERENCES, HEIGHT, PAIRWISE_RATIOS

FAMILY = "shape_ratio"

__all__ = [
    "FAMILY",
    "circumference_height_ratio",
    "log_circumference_height_ratio",
    "pairwise_circumference_ratio",
    "log_pairwise_circumference_ratio",
    "circumference_difference_over_height",
    "FEATURES",
]


def circumference_height_ratio(circumference_cm: object, height_cm: object) -> Value:
    """Circumference / height (both cm, dimensionless)."""
    circ = positive("circumference_cm", circumference_cm)
    height = positive("height_cm", height_cm)
    if circ is None or height is None:
        return None
    return circ / height


def log_circumference_height_ratio(
    circumference_cm: object, height_cm: object
) -> Value:
    """ln(circumference / height)."""
    ratio = circumference_height_ratio(circumference_cm, height_cm)
    return None if ratio is None else math.log(ratio)


def pairwise_circumference_ratio(
    numerator_cm: object, denominator_cm: object
) -> Value:
    """Numerator circumference / denominator circumference (cm/cm)."""
    numerator = positive("numerator_cm", numerator_cm)
    denominator = positive("denominator_cm", denominator_cm)
    if numerator is None or denominator is None:
        return None
    return numerator / denominator


def log_pairwise_circumference_ratio(
    numerator_cm: object, denominator_cm: object
) -> Value:
    """ln(numerator / denominator) for a circumference pair."""
    ratio = pairwise_circumference_ratio(numerator_cm, denominator_cm)
    return None if ratio is None else math.log(ratio)


def circumference_difference_over_height(
    first_cm: object, second_cm: object, height_cm: object
) -> Value:
    """(first - second) / height, signed, dimensionless."""
    first = positive("first_cm", first_cm)
    second = positive("second_cm", second_cm)
    height = positive("height_cm", height_cm)
    if first is None or second is None or height is None:
        return None
    return (first - second) / height


def _height_ratio_name(site: str) -> str:
    # Reuse the existing derived_index name for waist.
    return "waist_height_ratio" if site == "waist" else f"{site}_height_ratio"


def _pair_name(numerator: str, denominator: str) -> str:
    # Reuse the existing derived_index name for waist/hip.
    if (numerator, denominator) == ("waist", "hip"):
        return "waist_hip_ratio"
    return f"{numerator}_{denominator}_ratio"


def _build_features() -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = []
    for site, variable in CIRCUMFERENCES.items():
        name = _height_ratio_name(site)
        specs.append(
            FeatureSpec(
                name=name,
                family=FAMILY,
                formula=f"{variable} / {HEIGHT}",
                unit="ratio",
                sources=(variable, HEIGHT),
                compute=lambda row, v=variable: circumference_height_ratio(
                    get(row, v), get(row, HEIGHT)
                ),
            )
        )
        specs.append(
            FeatureSpec(
                name=f"log_{name}",
                family=FAMILY,
                formula=f"ln({variable} / {HEIGHT})",
                unit="log ratio",
                sources=(variable, HEIGHT),
                compute=lambda row, v=variable: log_circumference_height_ratio(
                    get(row, v), get(row, HEIGHT)
                ),
            )
        )
    for numerator, denominator in PAIRWISE_RATIOS:
        num_var = CIRCUMFERENCES[numerator]
        den_var = CIRCUMFERENCES[denominator]
        name = _pair_name(numerator, denominator)
        specs.append(
            FeatureSpec(
                name=name,
                family=FAMILY,
                formula=f"{num_var} / {den_var}",
                unit="ratio",
                sources=(num_var, den_var),
                compute=lambda row, a=num_var, b=den_var: (
                    pairwise_circumference_ratio(get(row, a), get(row, b))
                ),
            )
        )
        specs.append(
            FeatureSpec(
                name=f"log_{name}",
                family=FAMILY,
                formula=f"ln({num_var} / {den_var})",
                unit="log ratio",
                sources=(num_var, den_var),
                compute=lambda row, a=num_var, b=den_var: (
                    log_pairwise_circumference_ratio(get(row, a), get(row, b))
                ),
            )
        )
        specs.append(
            FeatureSpec(
                name=f"{numerator}_minus_{denominator}_over_height",
                family=FAMILY,
                formula=f"({num_var} - {den_var}) / {HEIGHT}",
                unit="ratio",
                sources=(num_var, den_var, HEIGHT),
                compute=lambda row, a=num_var, b=den_var: (
                    circumference_difference_over_height(
                        get(row, a), get(row, b), get(row, HEIGHT)
                    )
                ),
            )
        )
    return tuple(specs)


FEATURES: tuple[FeatureSpec, ...] = _build_features()
