"""Family ``geometric_volume``: area/volume proxies and shell geometry.

Circular cross-section throughout (schema.md section 10): area proxy
``A = C^2 / (4*pi)`` for circumference ``C`` in cm. The canonical
``circumference^2 x height`` volume proxy is implemented literally
(without the ``1/(4*pi)`` factor), so it is proportional to, but not
equal to, a cylinder volume; segment volumes use the area proxy times
a height-proportion segment length and are true cm^3 proxies.

Segment length proportions are the provisional anatomical placeholders
from schema.md section 10.4 (``L_seg = p_seg * height_cm``), explicitly
assumptions to be replaced by pooled estimates. Measured segment
lengths are not used here; that choice is listed as unconfirmed.

Shell geometry is the pinch form with compression factor alpha = 1
(schema.md sections 10.1-10.3): core circumference
``C_core = C - pi * S_cm`` with ``S_cm = skinfold_mm / 10``, shell area
``A_shell = C*S_cm/2 - pi*S_cm^2/4``. A non-positive core is
geometrically impossible and yields ``None``, never a clipped value.
"""

from __future__ import annotations

import math

from .common import FeatureSpec, Row, Value, get, non_negative, positive
from .variables import CIRCUMFERENCES, HEIGHT, SHELL_SITES, SKINFOLDS

FAMILY = "geometric_volume"

# Provisional height proportions (schema.md section 10.4 placeholders).
SEGMENT_HEIGHT_PROPORTIONS: dict[str, float] = {
    "upper_arm": 0.19,
    "forearm": 0.16,
    "thigh": 0.245,
    "calf": 0.246,  # shank (knee-ankle) proportion
    "trunk": 0.30,
}

# Limb segments summed bilaterally in total-volume features.
_LIMB_SEGMENTS = ("upper_arm", "forearm", "thigh", "calf")
# Shell-volume segments: (segment, circumference site, skinfold site).
# Trunk shell uses the waist circumference with the abdominal pinch.
_SHELL_SEGMENTS = (
    ("upper_arm", "upper_arm", "triceps"),
    ("thigh", "thigh", "thigh"),
    ("calf", "calf", "calf"),
    ("trunk", "waist", "abdominal"),
)

__all__ = [
    "FAMILY",
    "SEGMENT_HEIGHT_PROPORTIONS",
    "area_proxy_cm2",
    "circ2_height_volume_proxy_cm3",
    "segment_length_cm",
    "segment_volume_proxy_cm3",
    "trunk_frustum_volume_proxy_cm3",
    "core_circumference_cm",
    "shell_area_cm2",
    "shell_volume_proxy_cm3",
    "core_circumference_over_height",
    "total_segment_volume_proxy_cm3",
    "total_segment_shell_volume_proxy_cm3",
    "FEATURES",
]


def area_proxy_cm2(circumference_cm: object) -> Value:
    """Circular area proxy ``C^2 / (4*pi)`` in cm^2."""
    circ = positive("circumference_cm", circumference_cm)
    if circ is None:
        return None
    return circ**2 / (4.0 * math.pi)


def circ2_height_volume_proxy_cm3(
    circumference_cm: object, height_cm: object
) -> Value:
    """Canonical volume proxy ``C^2 * height`` (cm^3 scale, no 1/(4*pi))."""
    circ = positive("circumference_cm", circumference_cm)
    height = positive("height_cm", height_cm)
    if circ is None or height is None:
        return None
    return circ**2 * height


def segment_length_cm(segment: str, height_cm: object) -> Value:
    """Height-proportion segment length ``p_seg * height_cm`` in cm."""
    if segment not in SEGMENT_HEIGHT_PROPORTIONS:
        raise ValueError(f"unknown segment {segment!r}")
    height = positive("height_cm", height_cm)
    if height is None:
        return None
    return SEGMENT_HEIGHT_PROPORTIONS[segment] * height


def segment_volume_proxy_cm3(
    segment: str, circumference_cm: object, height_cm: object
) -> Value:
    """Cylinder segment volume ``A * L_seg`` in cm^3 (one side)."""
    area = area_proxy_cm2(circumference_cm)
    length = segment_length_cm(segment, height_cm)
    if area is None or length is None:
        return None
    return area * length


def trunk_frustum_volume_proxy_cm3(
    waist_cm: object, hip_cm: object, height_cm: object
) -> Value:
    """Trunk frustum volume (waist<->hip) in cm^3, schema.md section 10.3.

    ``V = (L/3) * (A_waist + A_hip + sqrt(A_waist * A_hip))`` with
    ``L = 0.30 * height_cm``.
    """
    waist_area = area_proxy_cm2(waist_cm)
    hip_area = area_proxy_cm2(hip_cm)
    length = segment_length_cm("trunk", height_cm)
    if waist_area is None or hip_area is None or length is None:
        return None
    return (length / 3.0) * (
        waist_area + hip_area + math.sqrt(waist_area * hip_area)
    )


def core_circumference_cm(
    circumference_cm: object, skinfold_mm: object
) -> Value:
    """Pinch shell core circumference ``C - pi * S_cm`` in cm.

    ``None`` if inputs are missing/invalid or the core is non-positive.
    """
    circ = positive("circumference_cm", circumference_cm)
    skinfold = non_negative("skinfold_mm", skinfold_mm)
    if circ is None or skinfold is None:
        return None
    core = circ - math.pi * (skinfold / 10.0)
    return core if core > 0.0 else None


def shell_area_cm2(circumference_cm: object, skinfold_mm: object) -> Value:
    """Pinch shell (annulus) area ``C*S_cm/2 - pi*S_cm^2/4`` in cm^2."""
    circ = positive("circumference_cm", circumference_cm)
    skinfold = non_negative("skinfold_mm", skinfold_mm)
    if circ is None or skinfold is None:
        return None
    if core_circumference_cm(circ, skinfold) is None:
        return None
    s_cm = skinfold / 10.0
    return circ * s_cm / 2.0 - math.pi * s_cm**2 / 4.0


def shell_volume_proxy_cm3(
    segment: str,
    circumference_cm: object,
    skinfold_mm: object,
    height_cm: object,
) -> Value:
    """Shell volume extension ``A_shell * L_seg`` in cm^3 (one side)."""
    area = shell_area_cm2(circumference_cm, skinfold_mm)
    length = segment_length_cm(segment, height_cm)
    if area is None or length is None:
        return None
    return area * length


def core_circumference_over_height(
    circumference_cm: object, skinfold_mm: object, height_cm: object
) -> Value:
    """Core circumference / height (dimensionless)."""
    core = core_circumference_cm(circumference_cm, skinfold_mm)
    height = positive("height_cm", height_cm)
    if core is None or height is None:
        return None
    return core / height


def _segment_volumes(row: Row) -> dict[str, Value]:
    volumes: dict[str, Value] = {
        segment: segment_volume_proxy_cm3(
            segment, get(row, CIRCUMFERENCES[segment]), get(row, HEIGHT)
        )
        for segment in _LIMB_SEGMENTS
    }
    volumes["trunk"] = trunk_frustum_volume_proxy_cm3(
        get(row, CIRCUMFERENCES["waist"]),
        get(row, CIRCUMFERENCES["hip"]),
        get(row, HEIGHT),
    )
    return volumes


def total_segment_volume_proxy_cm3(row: Row) -> Value:
    """Sum of segment volume proxies in cm^3.

    Limb segments (upper arm, forearm, thigh, calf) count both sides;
    the trunk frustum counts once. ``None`` if any segment is missing.
    """
    volumes = _segment_volumes(row)
    if any(value is None for value in volumes.values()):
        return None
    return (
        2.0 * sum(volumes[s] for s in _LIMB_SEGMENTS)  # type: ignore[arg-type]
        + volumes["trunk"]  # type: ignore[operator]
    )


def _shell_volumes(row: Row) -> dict[str, Value]:
    return {
        segment: shell_volume_proxy_cm3(
            segment,
            get(row, CIRCUMFERENCES[circ_site]),
            get(row, SKINFOLDS[skinfold_site]),
            get(row, HEIGHT),
        )
        for segment, circ_site, skinfold_site in _SHELL_SEGMENTS
    }


def total_segment_shell_volume_proxy_cm3(row: Row) -> Value:
    """Sum of shell volume proxies in cm^3 (limbs bilateral, trunk once)."""
    volumes = _shell_volumes(row)
    if any(value is None for value in volumes.values()):
        return None
    return (
        2.0
        * (volumes["upper_arm"] + volumes["thigh"] + volumes["calf"])  # type: ignore[operator]
        + volumes["trunk"]  # type: ignore[operator]
    )


def _build_features() -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = []
    for site, variable in CIRCUMFERENCES.items():
        specs.append(
            FeatureSpec(
                name=f"{site}_area_proxy_cm2",
                family=FAMILY,
                formula=f"{variable}^2 / (4*pi)",
                unit="cm2",
                sources=(variable,),
                compute=lambda row, v=variable: area_proxy_cm2(get(row, v)),
            )
        )
        specs.append(
            FeatureSpec(
                name=f"{site}_circ2_height_volume_proxy_cm3",
                family=FAMILY,
                formula=f"{variable}^2 * {HEIGHT}",
                unit="cm3 (proxy scale)",
                sources=(variable, HEIGHT),
                compute=lambda row, v=variable: circ2_height_volume_proxy_cm3(
                    get(row, v), get(row, HEIGHT)
                ),
            )
        )
    for segment in _LIMB_SEGMENTS:
        variable = CIRCUMFERENCES[segment]
        p = SEGMENT_HEIGHT_PROPORTIONS[segment]
        specs.append(
            FeatureSpec(
                name=f"segment_volume_proxy_{segment}_cm3",
                family=FAMILY,
                formula=(
                    f"({variable}^2 / (4*pi)) * {p} * {HEIGHT} "
                    f"(one side, cylinder)"
                ),
                unit="cm3",
                sources=(variable, HEIGHT),
                compute=lambda row, s=segment, v=variable: (
                    segment_volume_proxy_cm3(s, get(row, v), get(row, HEIGHT))
                ),
            )
        )
    waist_var, hip_var = CIRCUMFERENCES["waist"], CIRCUMFERENCES["hip"]
    specs.append(
        FeatureSpec(
            name="segment_volume_proxy_trunk_cm3",
            family=FAMILY,
            formula=(
                f"frustum({waist_var}, {hip_var}, "
                f"{SEGMENT_HEIGHT_PROPORTIONS['trunk']} * {HEIGHT})"
            ),
            unit="cm3",
            sources=(waist_var, hip_var, HEIGHT),
            compute=lambda row: trunk_frustum_volume_proxy_cm3(
                get(row, waist_var), get(row, hip_var), get(row, HEIGHT)
            ),
        )
    )
    total_sources = tuple(
        [CIRCUMFERENCES[s] for s in _LIMB_SEGMENTS]
        + [waist_var, hip_var, HEIGHT]
    )
    specs.append(
        FeatureSpec(
            name="total_segment_volume_proxy_cm3",
            family=FAMILY,
            formula=(
                "2*(segment_volume_proxy_upper_arm + forearm + thigh "
                "+ calf) + segment_volume_proxy_trunk"
            ),
            unit="cm3",
            sources=total_sources,
            compute=total_segment_volume_proxy_cm3,
        )
    )
    for segment, circ_site, skinfold_site in _SHELL_SEGMENTS:
        circ_var = CIRCUMFERENCES[circ_site]
        skin_var = SKINFOLDS[skinfold_site]
        p = SEGMENT_HEIGHT_PROPORTIONS[segment]
        specs.append(
            FeatureSpec(
                name=f"segment_shell_volume_proxy_{segment}_cm3",
                family=FAMILY,
                formula=(
                    f"shell_area({circ_var}, {skin_var}) * {p} * {HEIGHT} "
                    f"(one side)"
                ),
                unit="cm3",
                sources=(circ_var, skin_var, HEIGHT),
                compute=lambda row, s=segment, c=circ_var, k=skin_var: (
                    shell_volume_proxy_cm3(
                        s, get(row, c), get(row, k), get(row, HEIGHT)
                    )
                ),
            )
        )
    shell_sources = tuple(
        dict.fromkeys(
            [CIRCUMFERENCES[c] for _, c, _ in _SHELL_SEGMENTS]
            + [SKINFOLDS[k] for _, _, k in _SHELL_SEGMENTS]
            + [HEIGHT]
        )
    )
    specs.append(
        FeatureSpec(
            name="total_segment_shell_volume_proxy_cm3",
            family=FAMILY,
            formula=(
                "2*(segment_shell_volume_proxy_upper_arm + thigh + calf) "
                "+ segment_shell_volume_proxy_trunk"
            ),
            unit="cm3",
            sources=shell_sources,
            compute=total_segment_shell_volume_proxy_cm3,
        )
    )
    for site, skinfold_site in SHELL_SITES.items():
        circ_var = CIRCUMFERENCES[site]
        skin_var = SKINFOLDS[skinfold_site]
        specs.append(
            FeatureSpec(
                name=f"core_circ_{site}_over_height",
                family=FAMILY,
                formula=f"({circ_var} - pi * {skin_var}/10) / {HEIGHT}",
                unit="ratio",
                sources=(circ_var, skin_var, HEIGHT),
                compute=lambda row, c=circ_var, k=skin_var: (
                    core_circumference_over_height(
                        get(row, c), get(row, k), get(row, HEIGHT)
                    )
                ),
            )
        )
    return tuple(specs)


FEATURES: tuple[FeatureSpec, ...] = _build_features()
