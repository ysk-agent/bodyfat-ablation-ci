"""Family ``age_transform``: age powers, log age, interactions, hinge.

Age is in years. Interactions multiply age by an already-defined
feature value (waist/height ratio, BMI, all-9 skinfold sum); if either
factor is missing the interaction is missing. No log-target code lives
here (that is unit N10, elsewhere).
"""

from __future__ import annotations

import math

from .common import FeatureSpec, Row, Value, as_float, get, non_negative, positive
from .density_proxy import bmi_kg_m2
from .shape_ratio import circumference_height_ratio
from .skinfold_transform import skinfold_sum_mm
from .variables import AGE, CIRCUMFERENCES, HEIGHT, SKINFOLDS, WEIGHT

FAMILY = "age_transform"

__all__ = [
    "FAMILY",
    "age_squared_years2",
    "log_age_years",
    "age_times_value",
    "age_over_40_hinge_years",
    "FEATURES",
]


def age_squared_years2(age_years: object) -> Value:
    """age_years^2; ``None`` for missing/negative age."""
    age = non_negative("age_years", age_years)
    return None if age is None else age**2


def log_age_years(age_years: object) -> Value:
    """ln(age_years); ``None`` for missing/non-positive age."""
    age = positive("age_years", age_years)
    return None if age is None else math.log(age)


def age_times_value(age_years: object, value: object) -> Value:
    """age_years * value; ``None`` if either factor is missing.

    Age must be non-negative; the value factor may be any finite number
    (interaction partners here are non-negative in practice).
    """
    age = non_negative("age_years", age_years)
    factor = as_float("value", value)
    if age is None or factor is None:
        return None
    return age * factor


def age_over_40_hinge_years(age_years: object) -> Value:
    """(age_years - 40)+ = max(age_years - 40, 0), in years."""
    age = non_negative("age_years", age_years)
    return None if age is None else max(age - 40.0, 0.0)


def _build_features() -> tuple[FeatureSpec, ...]:
    waist_var = CIRCUMFERENCES["waist"]
    skinfold_vars = tuple(SKINFOLDS.values())
    return (
        FeatureSpec(
            name="age_squared_years2",
            family=FAMILY,
            formula=f"{AGE}^2",
            unit="years2",
            sources=(AGE,),
            compute=lambda row: age_squared_years2(get(row, AGE)),
        ),
        FeatureSpec(
            name="log_age_years",
            family=FAMILY,
            formula=f"ln({AGE})",
            unit="log years",
            sources=(AGE,),
            compute=lambda row: log_age_years(get(row, AGE)),
        ),
        FeatureSpec(
            name="age_x_waist_height_ratio",
            family=FAMILY,
            formula=f"{AGE} * ({waist_var} / {HEIGHT})",
            unit="years",
            sources=(AGE, waist_var, HEIGHT),
            compute=lambda row: age_times_value(
                get(row, AGE),
                circumference_height_ratio(get(row, waist_var), get(row, HEIGHT)),
            ),
        ),
        FeatureSpec(
            name="age_x_bmi",
            family=FAMILY,
            formula=f"{AGE} * bmi_kg_m2 (BMI from {WEIGHT}/{HEIGHT})",
            unit="years*kg/m2",
            sources=(AGE, WEIGHT, HEIGHT),
            compute=lambda row: age_times_value(
                get(row, AGE), bmi_kg_m2(get(row, WEIGHT), get(row, HEIGHT))
            ),
        ),
        FeatureSpec(
            name="age_x_skinfold_sum_all9",
            family=FAMILY,
            formula=f"{AGE} * skinfold_sum_all9_mm",
            unit="years*mm",
            sources=(AGE,) + skinfold_vars,
            compute=lambda row: age_times_value(
                get(row, AGE),
                skinfold_sum_mm([get(row, v) for v in skinfold_vars]),
            ),
        ),
        FeatureSpec(
            name="age_over_40_hinge_years",
            family=FAMILY,
            formula=f"max({AGE} - 40, 0)",
            unit="years",
            sources=(AGE,),
            compute=lambda row: age_over_40_hinge_years(get(row, AGE)),
        ),
    )


FEATURES: tuple[FeatureSpec, ...] = _build_features()
