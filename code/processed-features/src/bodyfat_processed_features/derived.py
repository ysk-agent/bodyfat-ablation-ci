"""Pure row-level derived features for the processed condition (P8).

These are the unstandardized quantities that
:class:`~bodyfat_processed_features.standardizer.ProcessedFeatureTransformer`
emits directly and/or z-standardizes within sex. They implement the
role restrictions from ``research/feature-engineering/feature-candidates.md``
("Processing sex, weight, and height"):

* Height appears only as the denominator of dimensionless
  circumference/height ratios (and inside volume proxies). It is never
  emitted as a standalone feature here.
* Weight appears only inside density proxies:
  ``weight / (waist^2 * height)`` and ``weight / segment-volume proxy``.
  There is deliberately no BMI form (weight over height or height
  squared) in this package.
* Sex is not read here at all; it enters only through the reference
  statistics in the standardizer.

Feature names follow unit N4 where N4 already defines the quantity
(``<site>_height_ratio``, ``log_waist_hip_ratio``,
``weight_over_waist_circ2_height_kg_cm3``,
``weight_over_total_segment_volume_g_cm3``,
``weight_over_trunk_segment_volume_g_cm3``), so outputs join with the
N4 registry on name. Note the N3 definition book names the waist
density ``weight_waist_height_density_kg_m3`` with metre denominators;
that quantity is exactly ``1e6`` times
``weight_over_waist_circ2_height_kg_cm3`` here.

Segment volumes use the same construction as N4 ``geometric_volume``:
circular area proxy ``A = C^2 / (4*pi)``, cylinder limb segments with
the provisional schema.md section 10.4 height proportions, a
waist<->hip frustum trunk, and limb segments counted bilaterally in
the total. The proportions are placeholders, not pooled estimates;
they are copied (not imported) so this package stays disjoint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .common import CIRCUMFERENCES, HEIGHT, WEIGHT, Row, Value, positive

__all__ = [
    "DerivedFeatureSpec",
    "DERIVED_FEATURES",
    "DERIVED_FEATURE_NAMES",
    "HEIGHT_RATIO_FEATURES",
    "DENSITY_PROXY_FEATURES",
    "LOG_WAIST_HIP_RATIO",
    "SEGMENT_HEIGHT_PROPORTIONS",
    "circumference_height_ratio",
    "log_circumference_height_ratio",
    "waist_hip_ratio",
    "log_waist_hip_ratio",
    "weight_over_waist_circ2_height_kg_cm3",
    "total_segment_volume_proxy_cm3",
    "trunk_segment_volume_proxy_cm3",
    "weight_over_total_segment_volume_g_cm3",
    "weight_over_trunk_segment_volume_g_cm3",
    "compute_derived_features",
]

LOG_WAIST_HIP_RATIO = "log_waist_hip_ratio"

# Provisional height proportions (schema.md section 10.4 placeholders,
# identical to N4 geometric_volume.SEGMENT_HEIGHT_PROPORTIONS).
SEGMENT_HEIGHT_PROPORTIONS: dict[str, float] = {
    "upper_arm": 0.19,
    "forearm": 0.16,
    "thigh": 0.245,
    "calf": 0.246,  # shank (knee-ankle) proportion
    "trunk": 0.30,
}

_LIMB_SEGMENTS = ("upper_arm", "forearm", "thigh", "calf")


@dataclass(frozen=True)
class DerivedFeatureSpec:
    """One derived feature: identity plus a pure row -> value function."""

    name: str
    formula: str
    unit: str
    sources: tuple[str, ...]
    compute: Callable[[Row], Value]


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


def waist_hip_ratio(waist_circ_cm: object, hip_circ_cm: object) -> Value:
    """Waist / hip circumference ratio (dimensionless).

    The raw base feature of the sex-normalized hip variant
    (``z_sex_log_waist_hip_ratio``, legacy alias
    ``z_log_waist_hip_ratio``) and of the raw-ratio ablation arm.
    """
    waist = positive("waist_circ_cm", waist_circ_cm)
    hip = positive("hip_buttock_circ_cm", hip_circ_cm)
    if waist is None or hip is None:
        return None
    return waist / hip


def log_waist_hip_ratio(waist_circ_cm: object, hip_circ_cm: object) -> Value:
    """ln(waist / hip), the unstandardized input to the hip feature.

    The emitted feature is ``z_log_waist_hip_ratio`` (standardized
    within sex on training-fold statistics); this raw log ratio is
    exposed for inspection and for the raw-ratio ablation arm.
    """
    waist = positive("waist_circ_cm", waist_circ_cm)
    hip = positive("hip_buttock_circ_cm", hip_circ_cm)
    if waist is None or hip is None:
        return None
    return math.log(waist / hip)


def weight_over_waist_circ2_height_kg_cm3(
    weight_kg: object, waist_circ_cm: object, height_cm: object
) -> Value:
    """``weight_kg / (waist_circ_cm^2 * height_cm)`` in kg/cm^3.

    Literal cm denominators, as in N4. This is weight over the
    canonical waist volume proxy ``waist^2 * height`` up to the kg/g
    scale factor.
    """
    weight = positive("weight_kg", weight_kg)
    waist = positive("waist_circ_cm", waist_circ_cm)
    height = positive("height_cm", height_cm)
    if weight is None or waist is None or height is None:
        return None
    return weight / (waist**2 * height)


def _area_proxy_cm2(circumference_cm: Value) -> Value:
    if circumference_cm is None:
        return None
    return circumference_cm**2 / (4.0 * math.pi)


def _segment_volume_proxy_cm3(segment: str, row: Row) -> Value:
    area = _area_proxy_cm2(
        positive(
            CIRCUMFERENCES[segment], row.get(CIRCUMFERENCES[segment])
        )
    )
    height = positive(HEIGHT, row.get(HEIGHT))
    if area is None or height is None:
        return None
    return area * SEGMENT_HEIGHT_PROPORTIONS[segment] * height


def trunk_segment_volume_proxy_cm3(row: Row) -> Value:
    """Trunk frustum volume (waist<->hip) in cm^3.

    ``V = (L/3) * (A_waist + A_hip + sqrt(A_waist * A_hip))`` with
    ``L = 0.30 * height_cm`` and ``A = C^2 / (4*pi)``.
    """
    waist_area = _area_proxy_cm2(
        positive(CIRCUMFERENCES["waist"], row.get(CIRCUMFERENCES["waist"]))
    )
    hip_area = _area_proxy_cm2(
        positive(CIRCUMFERENCES["hip"], row.get(CIRCUMFERENCES["hip"]))
    )
    height = positive(HEIGHT, row.get(HEIGHT))
    if waist_area is None or hip_area is None or height is None:
        return None
    length = SEGMENT_HEIGHT_PROPORTIONS["trunk"] * height
    return (length / 3.0) * (
        waist_area + hip_area + math.sqrt(waist_area * hip_area)
    )


def total_segment_volume_proxy_cm3(row: Row) -> Value:
    """Sum of segment volume proxies in cm^3, or ``None``.

    Limb segments (upper arm, forearm, thigh, calf) count both sides;
    the trunk frustum counts once. ``None`` if any component input
    (upper-arm, forearm, thigh, calf, waist, hip circumference, or
    height) is missing or non-positive: a partial volume proxy is a
    different quantity, not an approximation of this one.
    """
    limbs = [_segment_volume_proxy_cm3(segment, row) for segment in _LIMB_SEGMENTS]
    trunk = trunk_segment_volume_proxy_cm3(row)
    if trunk is None or any(value is None for value in limbs):
        return None
    return 2.0 * sum(limbs) + trunk  # type: ignore[arg-type]


def _weight_over_volume_g_cm3(weight_kg: object, volume_cm3: Value) -> Value:
    weight = positive("weight_kg", weight_kg)
    if weight is None or volume_cm3 is None or volume_cm3 <= 0.0:
        return None
    return weight * 1000.0 / volume_cm3


def weight_over_total_segment_volume_g_cm3(row: Row) -> Value:
    """``weight_kg * 1000 / total_segment_volume_proxy_cm3`` in g/cm^3."""
    return _weight_over_volume_g_cm3(
        row.get(WEIGHT), total_segment_volume_proxy_cm3(row)
    )


def weight_over_trunk_segment_volume_g_cm3(row: Row) -> Value:
    """``weight_kg * 1000 / trunk frustum volume`` in g/cm^3.

    Needs only weight, waist, hip, and height, so it stays computable
    in panels where the limb circumferences behind the total segment
    volume are absent (but hip is present).
    """
    return _weight_over_volume_g_cm3(
        row.get(WEIGHT), trunk_segment_volume_proxy_cm3(row)
    )


def _log_of(value: Value) -> Value:
    if value is None or value <= 0.0:
        return None
    return math.log(value)


def _height_ratio_name(site: str) -> str:
    # Reuse the existing derived_index name for waist, as N4 does.
    return "waist_height_ratio" if site == "waist" else f"{site}_height_ratio"


def _build_features() -> tuple[DerivedFeatureSpec, ...]:
    specs: list[DerivedFeatureSpec] = []
    for site, variable in CIRCUMFERENCES.items():
        name = _height_ratio_name(site)
        specs.append(
            DerivedFeatureSpec(
                name=name,
                formula=f"{variable} / {HEIGHT}",
                unit="ratio",
                sources=(variable, HEIGHT),
                compute=lambda row, v=variable: circumference_height_ratio(
                    row.get(v), row.get(HEIGHT)
                ),
            )
        )
        specs.append(
            DerivedFeatureSpec(
                name=f"log_{name}",
                formula=f"ln({variable} / {HEIGHT})",
                unit="log ratio",
                sources=(variable, HEIGHT),
                compute=lambda row, v=variable: log_circumference_height_ratio(
                    row.get(v), row.get(HEIGHT)
                ),
            )
        )
    waist_var = CIRCUMFERENCES["waist"]
    hip_var = CIRCUMFERENCES["hip"]
    total_sources = tuple(
        [WEIGHT]
        + [CIRCUMFERENCES[s] for s in _LIMB_SEGMENTS]
        + [waist_var, hip_var, HEIGHT]
    )
    specs.append(
        DerivedFeatureSpec(
            name="waist_hip_ratio",
            formula=f"{waist_var} / {hip_var}",
            unit="ratio",
            sources=(waist_var, hip_var),
            compute=lambda row: waist_hip_ratio(
                row.get(waist_var), row.get(hip_var)
            ),
        )
    )
    specs.append(
        DerivedFeatureSpec(
            name=LOG_WAIST_HIP_RATIO,
            formula=f"ln({waist_var} / {hip_var})",
            unit="log ratio",
            sources=(waist_var, hip_var),
            compute=lambda row: log_waist_hip_ratio(
                row.get(waist_var), row.get(hip_var)
            ),
        )
    )
    density_specs = (
        DerivedFeatureSpec(
            name="weight_over_waist_circ2_height_kg_cm3",
            formula=f"{WEIGHT} / ({waist_var}^2 * {HEIGHT})",
            unit="kg/cm3",
            sources=(WEIGHT, waist_var, HEIGHT),
            compute=lambda row: weight_over_waist_circ2_height_kg_cm3(
                row.get(WEIGHT), row.get(waist_var), row.get(HEIGHT)
            ),
        ),
        DerivedFeatureSpec(
            name="weight_over_total_segment_volume_g_cm3",
            formula=f"{WEIGHT} * 1000 / total_segment_volume_proxy_cm3",
            unit="g/cm3",
            sources=total_sources,
            compute=weight_over_total_segment_volume_g_cm3,
        ),
        DerivedFeatureSpec(
            name="weight_over_trunk_segment_volume_g_cm3",
            formula=f"{WEIGHT} * 1000 / segment_volume_proxy_trunk_cm3",
            unit="g/cm3",
            sources=(WEIGHT, waist_var, hip_var, HEIGHT),
            compute=weight_over_trunk_segment_volume_g_cm3,
        ),
    )
    for spec in density_specs:
        specs.append(spec)
        specs.append(
            DerivedFeatureSpec(
                name=f"log_{spec.name}",
                formula=f"ln({spec.name})",
                unit=f"log {spec.unit}",
                sources=spec.sources,
                compute=lambda row, s=spec: _log_of(s.compute(row)),
            )
        )
    return tuple(specs)


DERIVED_FEATURES: tuple[DerivedFeatureSpec, ...] = _build_features()
DERIVED_FEATURE_NAMES: tuple[str, ...] = tuple(s.name for s in DERIVED_FEATURES)

HEIGHT_RATIO_FEATURES: tuple[str, ...] = tuple(
    _height_ratio_name(site) for site in CIRCUMFERENCES
)
DENSITY_PROXY_FEATURES: tuple[str, ...] = (
    "weight_over_waist_circ2_height_kg_cm3",
    "weight_over_total_segment_volume_g_cm3",
    "weight_over_trunk_segment_volume_g_cm3",
)

_BY_NAME: dict[str, DerivedFeatureSpec] = {s.name: s for s in DERIVED_FEATURES}


def compute_derived_features(row: Row) -> dict[str, Value]:
    """All derived features for one row: ``{name: float | None}``.

    Pure and stateless: the result depends only on ``row``. Keys are in
    registry order. This is the unstandardized layer; reference-group
    standardization lives in the standardizer and is the only place
    training-fold statistics enter.
    """
    return {spec.name: spec.compute(row) for spec in DERIVED_FEATURES}
