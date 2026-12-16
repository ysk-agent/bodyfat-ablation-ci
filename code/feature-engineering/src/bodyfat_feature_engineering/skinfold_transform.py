"""Family ``skinfold_transform``: log skinfolds, sums, ratios, shell.

Skinfolds are pinch readings in mm. The all-site sum requires all nine
contract skinfold sites: the existing ``skinfold_sum_mm`` is a sum of
*available* skinfolds (schema variables.csv), so sums over different
site sets are different features; this package therefore names its sum
``skinfold_sum_all9_mm`` and never sums a partial site set. Whether N3
wants additional named sub-sums is listed as unconfirmed.

Trunk/limb ratio is the ratio of site means (5 trunk sites, 4 limb
sites), requiring every site; a sum ratio would weight the trunk by
its larger site count. Site classification is in ``variables.py``.
"""

from __future__ import annotations

import math
from typing import Sequence

from .common import (
    FeatureSpec,
    Row,
    Value,
    get,
    non_negative,
    positive,
    sum_values,
)
from .geometric_volume import area_proxy_cm2, shell_area_cm2
from .variables import (
    CIRCUMFERENCES,
    LIMB_SKINFOLDS,
    SHELL_SITES,
    SKINFOLD_CIRCUMFERENCE,
    SKINFOLDS,
    TRUNK_SKINFOLDS,
)

FAMILY = "skinfold_transform"

__all__ = [
    "FAMILY",
    "log_skinfold_mm",
    "skinfold_sum_mm",
    "log_skinfold_sum_mm",
    "trunk_limb_skinfold_ratio",
    "subscapular_triceps_ratio",
    "skinfold_over_circumference",
    "shell_fraction",
    "FEATURES",
]


def log_skinfold_mm(skinfold_mm: object) -> Value:
    """ln(skinfold in mm); ``None`` for missing/non-positive readings."""
    skinfold = positive("skinfold_mm", skinfold_mm)
    return None if skinfold is None else math.log(skinfold)


def skinfold_sum_mm(values_mm: Sequence[object]) -> Value:
    """Sum of an explicit skinfold site set in mm.

    ``None`` if any site in the set is missing or negative; a partial
    sum is never returned. An empty site set raises ``ValueError``.
    """
    if len(values_mm) == 0:
        raise ValueError("skinfold site set must not be empty")
    return sum_values("skinfold_mm", values_mm)


def log_skinfold_sum_mm(values_mm: Sequence[object]) -> Value:
    """ln(sum of an explicit skinfold site set in mm)."""
    total = skinfold_sum_mm(values_mm)
    if total is None or total <= 0.0:
        return None
    return math.log(total)


def trunk_limb_skinfold_ratio(
    trunk_values_mm: Sequence[object], limb_values_mm: Sequence[object]
) -> Value:
    """Mean trunk skinfold / mean limb skinfold (dimensionless)."""
    if len(trunk_values_mm) == 0 or len(limb_values_mm) == 0:
        raise ValueError("trunk and limb site sets must not be empty")
    trunk_sum = skinfold_sum_mm(trunk_values_mm)
    limb_sum = skinfold_sum_mm(limb_values_mm)
    if trunk_sum is None or limb_sum is None or limb_sum <= 0.0:
        return None
    return (trunk_sum / len(trunk_values_mm)) / (limb_sum / len(limb_values_mm))


def subscapular_triceps_ratio(
    subscapular_mm: object, triceps_mm: object
) -> Value:
    """Subscapular / triceps skinfold (mm/mm, dimensionless)."""
    subscapular = non_negative("subscapular_mm", subscapular_mm)
    triceps = positive("triceps_mm", triceps_mm)
    if subscapular is None or triceps is None:
        return None
    return subscapular / triceps


def skinfold_over_circumference(
    skinfold_mm: object, circumference_cm: object
) -> Value:
    """Skinfold (converted mm -> cm) / circumference in cm, dimensionless."""
    skinfold = non_negative("skinfold_mm", skinfold_mm)
    circ = positive("circumference_cm", circumference_cm)
    if skinfold is None or circ is None:
        return None
    return (skinfold / 10.0) / circ


def shell_fraction(circumference_cm: object, skinfold_mm: object) -> Value:
    """Shell area / total circular area (dimensionless, pinch form)."""
    shell = shell_area_cm2(circumference_cm, skinfold_mm)
    total = area_proxy_cm2(circumference_cm)
    if shell is None or total is None:
        return None
    return shell / total


def _all_skinfold_values(row: Row) -> list[object]:
    return [get(row, variable) for variable in SKINFOLDS.values()]


def _build_features() -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = []
    for site, variable in SKINFOLDS.items():
        specs.append(
            FeatureSpec(
                name=f"log_skinfold_{site}_mm",
                family=FAMILY,
                formula=f"ln({variable})",
                unit="log mm",
                sources=(variable,),
                compute=lambda row, v=variable: log_skinfold_mm(get(row, v)),
            )
        )
    all_vars = tuple(SKINFOLDS.values())
    specs.append(
        FeatureSpec(
            name="skinfold_sum_all9_mm",
            family=FAMILY,
            formula="sum of all 9 skinfold_*_mm sites (all required)",
            unit="mm",
            sources=all_vars,
            compute=lambda row: skinfold_sum_mm(_all_skinfold_values(row)),
        )
    )
    specs.append(
        FeatureSpec(
            name="log_skinfold_sum_all9_mm",
            family=FAMILY,
            formula="ln(skinfold_sum_all9_mm)",
            unit="log mm",
            sources=all_vars,
            compute=lambda row: log_skinfold_sum_mm(_all_skinfold_values(row)),
        )
    )
    trunk_vars = tuple(SKINFOLDS[s] for s in TRUNK_SKINFOLDS)
    limb_vars = tuple(SKINFOLDS[s] for s in LIMB_SKINFOLDS)
    specs.append(
        FeatureSpec(
            name="trunk_limb_skinfold_ratio",
            family=FAMILY,
            formula=(
                "mean(subscapular, suprailiac, abdominal, chest_pectoral, "
                "midaxillary) / mean(triceps, biceps, thigh, calf) skinfolds"
            ),
            unit="ratio",
            sources=trunk_vars + limb_vars,
            compute=lambda row: trunk_limb_skinfold_ratio(
                [get(row, v) for v in trunk_vars],
                [get(row, v) for v in limb_vars],
            ),
        )
    )
    specs.append(
        FeatureSpec(
            name="subscapular_triceps_skinfold_ratio",
            family=FAMILY,
            formula=(
                f"{SKINFOLDS['subscapular']} / {SKINFOLDS['triceps']}"
            ),
            unit="ratio",
            sources=(SKINFOLDS["subscapular"], SKINFOLDS["triceps"]),
            compute=lambda row: subscapular_triceps_ratio(
                get(row, SKINFOLDS["subscapular"]),
                get(row, SKINFOLDS["triceps"]),
            ),
        )
    )
    for site, variable in SKINFOLDS.items():
        circ_site = SKINFOLD_CIRCUMFERENCE[site]
        circ_var = CIRCUMFERENCES[circ_site]
        specs.append(
            FeatureSpec(
                name=f"skinfold_{site}_over_{circ_site}_circ",
                family=FAMILY,
                formula=f"({variable} / 10) / {circ_var}",
                unit="ratio",
                sources=(variable, circ_var),
                compute=lambda row, v=variable, c=circ_var: (
                    skinfold_over_circumference(get(row, v), get(row, c))
                ),
            )
        )
    for site, skinfold_site in SHELL_SITES.items():
        circ_var = CIRCUMFERENCES[site]
        skin_var = SKINFOLDS[skinfold_site]
        # Existing derived_shell names from contract.py.
        specs.append(
            FeatureSpec(
                name=f"shell_area_{site}_cm2",
                family=FAMILY,
                formula=(
                    f"{circ_var} * ({skin_var}/10) / 2 "
                    f"- pi * ({skin_var}/10)^2 / 4"
                ),
                unit="cm2",
                sources=(circ_var, skin_var),
                compute=lambda row, c=circ_var, k=skin_var: shell_area_cm2(
                    get(row, c), get(row, k)
                ),
            )
        )
        specs.append(
            FeatureSpec(
                name=f"shell_fraction_{site}",
                family=FAMILY,
                formula=f"shell_area_{site}_cm2 / ({circ_var}^2 / (4*pi))",
                unit="ratio",
                sources=(circ_var, skin_var),
                compute=lambda row, c=circ_var, k=skin_var: shell_fraction(
                    get(row, c), get(row, k)
                ),
            )
        )
    return tuple(specs)


FEATURES: tuple[FeatureSpec, ...] = _build_features()
