"""Family ``density_proxy``: weight over volume/height/waist proxies.

Unit care: BMI and the ponderal index convert height to metres
(``height_cm / 100``) so their units are kg/m^2 and kg/m^3.
``weight_over_waist_circ2`` and ``weight_over_waist_circ2_height`` keep
the literal cm denominators from the canonical family definition, so
their units are kg/cm^2 and kg/cm^3. Volume-density features convert
weight to grams so the unit is g/cm^3, comparable to body density.
"""

from __future__ import annotations

from .common import FeatureSpec, Row, Value, get, positive
from .geometric_volume import (
    total_segment_volume_proxy_cm3,
    trunk_frustum_volume_proxy_cm3,
)
from .variables import CIRCUMFERENCES, HEIGHT, WEIGHT

FAMILY = "density_proxy"

__all__ = [
    "FAMILY",
    "bmi_kg_m2",
    "ponderal_index_kg_m3",
    "weight_over_waist_circ2_kg_cm2",
    "weight_over_waist_circ2_height_kg_cm3",
    "weight_over_volume_g_cm3",
    "FEATURES",
]


def bmi_kg_m2(weight_kg: object, height_cm: object) -> Value:
    """Body mass index ``weight_kg / (height_cm/100)^2`` in kg/m^2."""
    weight = positive("weight_kg", weight_kg)
    height = positive("height_cm", height_cm)
    if weight is None or height is None:
        return None
    return weight / (height / 100.0) ** 2


def ponderal_index_kg_m3(weight_kg: object, height_cm: object) -> Value:
    """Ponderal index ``weight_kg / (height_cm/100)^3`` in kg/m^3."""
    weight = positive("weight_kg", weight_kg)
    height = positive("height_cm", height_cm)
    if weight is None or height is None:
        return None
    return weight / (height / 100.0) ** 3


def weight_over_waist_circ2_kg_cm2(
    weight_kg: object, waist_circ_cm: object
) -> Value:
    """``weight_kg / waist_circ_cm^2`` in kg/cm^2 (literal cm denominator)."""
    weight = positive("weight_kg", weight_kg)
    waist = positive("waist_circ_cm", waist_circ_cm)
    if weight is None or waist is None:
        return None
    return weight / waist**2


def weight_over_waist_circ2_height_kg_cm3(
    weight_kg: object, waist_circ_cm: object, height_cm: object
) -> Value:
    """``weight_kg / (waist_circ_cm^2 * height_cm)`` in kg/cm^3.

    This is also weight over the canonical waist volume proxy
    ``waist^2 * height`` up to the kg/g scale factor.
    """
    weight = positive("weight_kg", weight_kg)
    waist = positive("waist_circ_cm", waist_circ_cm)
    height = positive("height_cm", height_cm)
    if weight is None or waist is None or height is None:
        return None
    return weight / (waist**2 * height)


def weight_over_volume_g_cm3(weight_kg: object, volume_cm3: object) -> Value:
    """``weight_kg * 1000 / volume_cm3`` in g/cm^3."""
    weight = positive("weight_kg", weight_kg)
    volume = positive("volume_cm3", volume_cm3)
    if weight is None or volume is None:
        return None
    return weight * 1000.0 / volume


def _total_volume_density(row: Row) -> Value:
    return weight_over_volume_g_cm3(
        get(row, WEIGHT), total_segment_volume_proxy_cm3(row)
    )


def _trunk_volume_density(row: Row) -> Value:
    volume = trunk_frustum_volume_proxy_cm3(
        get(row, CIRCUMFERENCES["waist"]),
        get(row, CIRCUMFERENCES["hip"]),
        get(row, HEIGHT),
    )
    return weight_over_volume_g_cm3(get(row, WEIGHT), volume)


def _build_features() -> tuple[FeatureSpec, ...]:
    waist_var = CIRCUMFERENCES["waist"]
    hip_var = CIRCUMFERENCES["hip"]
    total_sources = tuple(
        dict.fromkeys(
            [WEIGHT]
            + [
                CIRCUMFERENCES[s]
                for s in ("upper_arm", "forearm", "thigh", "calf", "waist", "hip")
            ]
            + [HEIGHT]
        )
    )
    return (
        FeatureSpec(
            name="bmi_kg_m2",
            family=FAMILY,
            formula=f"{WEIGHT} / ({HEIGHT}/100)^2 (existing derived_index)",
            unit="kg/m2",
            sources=(WEIGHT, HEIGHT),
            compute=lambda row: bmi_kg_m2(get(row, WEIGHT), get(row, HEIGHT)),
        ),
        FeatureSpec(
            name="ponderal_index_kg_m3",
            family=FAMILY,
            formula=f"{WEIGHT} / ({HEIGHT}/100)^3",
            unit="kg/m3",
            sources=(WEIGHT, HEIGHT),
            compute=lambda row: ponderal_index_kg_m3(
                get(row, WEIGHT), get(row, HEIGHT)
            ),
        ),
        FeatureSpec(
            name="weight_over_waist_circ2_kg_cm2",
            family=FAMILY,
            formula=f"{WEIGHT} / {waist_var}^2",
            unit="kg/cm2",
            sources=(WEIGHT, waist_var),
            compute=lambda row: weight_over_waist_circ2_kg_cm2(
                get(row, WEIGHT), get(row, waist_var)
            ),
        ),
        FeatureSpec(
            name="weight_over_waist_circ2_height_kg_cm3",
            family=FAMILY,
            formula=f"{WEIGHT} / ({waist_var}^2 * {HEIGHT})",
            unit="kg/cm3",
            sources=(WEIGHT, waist_var, HEIGHT),
            compute=lambda row: weight_over_waist_circ2_height_kg_cm3(
                get(row, WEIGHT), get(row, waist_var), get(row, HEIGHT)
            ),
        ),
        FeatureSpec(
            name="weight_over_total_segment_volume_g_cm3",
            family=FAMILY,
            formula=f"{WEIGHT} * 1000 / total_segment_volume_proxy_cm3",
            unit="g/cm3",
            sources=total_sources,
            compute=_total_volume_density,
        ),
        FeatureSpec(
            name="weight_over_trunk_segment_volume_g_cm3",
            family=FAMILY,
            formula=(
                f"{WEIGHT} * 1000 / segment_volume_proxy_trunk_cm3 "
                f"(waist-volume-proxy interpretation; see README)"
            ),
            unit="g/cm3",
            sources=(WEIGHT, waist_var, hip_var, HEIGHT),
            compute=_trunk_volume_density,
        ),
    )


FEATURES: tuple[FeatureSpec, ...] = _build_features()
