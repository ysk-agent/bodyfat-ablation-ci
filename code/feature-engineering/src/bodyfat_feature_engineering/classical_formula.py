"""Family ``classical_formula``: published body-fat equations as features.

Coefficients are reimplemented as pure functions from
``code/baselines/src/bodyfat_baselines/formulas.py`` (not imported, not
edited), with the same sourced values. The one deliberate difference is
the invalid-input policy: baselines raise ``ValueError`` for
geometrically impossible inputs, while these feature transforms return
``None`` (missing), per the canonical missing rule. Sex values other
than male/female (including contract.py ``intersex_or_other`` and
``unknown``) yield ``None``.

Outputs are percent body fat (raw, unclipped) except
``upper_arm_fat_area_cm2`` (cm^2), which is numerically identical to
``shell_area_upper_arm_cm2`` in the skinfold family; both names are
kept because the canonical families list both, and an ablation should
not include both. Pairwise differences are signed, in percentage
points, over the seven percent estimates in the order listed in
``ESTIMATE_IDS`` (Tahara is men-only, so its differences are missing
for women).
"""

from __future__ import annotations

import math
from itertools import combinations

from .common import (
    FeatureSpec,
    Row,
    Value,
    as_float,
    get,
    non_negative,
    normalize_sex,
    positive,
)
from .density_proxy import bmi_kg_m2
from .geometric_volume import shell_area_cm2
from .variables import AGE, CIRCUMFERENCES, HEIGHT, SEX, SKINFOLDS, WEIGHT

FAMILY = "classical_formula"

ESTIMATE_IDS: tuple[str, ...] = (
    "rfm",
    "navy",
    "lean_waist_age",
    "lean_waist_triceps_age",
    "deurenberg",
    "nagamine_suzuki",
    "tahara_men",
)

__all__ = [
    "FAMILY",
    "ESTIMATE_IDS",
    "relative_fat_mass_percent",
    "us_navy_bf_percent",
    "lean_waist_age_bf_percent",
    "lean_waist_triceps_age_bf_percent",
    "deurenberg_adult_bf_percent",
    "nagamine_suzuki_bf_percent",
    "tahara_men_bf_percent",
    "upper_arm_fat_area_cm2",
    "estimate_difference_pct_points",
    "FEATURES",
]


def _brozek_bf_percent(density_g_ml: float) -> Value:
    """Brozek et al. (1963): BF% = 457/D - 414.2."""
    if density_g_ml <= 0.0:
        return None
    return 457.0 / density_g_ml - 414.2


def _siri_bf_percent(density_g_ml: float) -> Value:
    """Siri (1961): BF% = 495/D - 450."""
    if density_g_ml <= 0.0:
        return None
    return 495.0 / density_g_ml - 450.0


def relative_fat_mass_percent(
    sex: object, height_cm: object, waist_cm: object
) -> Value:
    """RFM, Woolcott & Bergman (2018): men 64 - 20*h/w, women 76 - 20*h/w."""
    sex_norm = normalize_sex(sex)
    height = positive("height_cm", height_cm)
    waist = positive("waist_cm", waist_cm)
    if sex_norm is None or height is None or waist is None:
        return None
    intercept = 64.0 if sex_norm == "male" else 76.0
    return intercept - 20.0 * (height / waist)


def us_navy_bf_percent(
    sex: object,
    height_cm: object,
    neck_cm: object,
    waist_cm: object,
    hip_cm: object = None,
) -> Value:
    """US Navy (Hodgdon & Beckett 1984) density + Siri (1961), lengths cm.

    Men: D = 1.0324 - 0.19077*log10(waist - neck) + 0.15456*log10(height).
    Women: D = 1.29579 - 0.35004*log10(waist + hip - neck)
    + 0.22100*log10(height); hip is required for women, ignored for men.
    A non-positive girth term yields ``None``.
    """
    sex_norm = normalize_sex(sex)
    height = positive("height_cm", height_cm)
    neck = positive("neck_cm", neck_cm)
    waist = positive("waist_cm", waist_cm)
    if sex_norm is None or height is None or neck is None or waist is None:
        return None
    if sex_norm == "male":
        girth = waist - neck
        if girth <= 0.0:
            return None
        density = (
            1.0324 - 0.19077 * math.log10(girth) + 0.15456 * math.log10(height)
        )
    else:
        hip = positive("hip_cm", hip_cm)
        if hip is None:
            return None
        girth = waist + hip - neck
        if girth <= 0.0:
            return None
        density = (
            1.29579 - 0.35004 * math.log10(girth) + 0.22100 * math.log10(height)
        )
    return _siri_bf_percent(density)


def lean_waist_age_bf_percent(
    sex: object, waist_cm: object, age_years: object
) -> Value:
    """Lean, Han & Deurenberg (1996), waist + age.

    Men: 0.567*waist + 0.101*age - 31.8.
    Women: 0.439*waist + 0.221*age - 9.4. Waist in cm, age in years.
    """
    sex_norm = normalize_sex(sex)
    waist = positive("waist_cm", waist_cm)
    age = non_negative("age_years", age_years)
    if sex_norm is None or waist is None or age is None:
        return None
    if sex_norm == "male":
        return 0.567 * waist + 0.101 * age - 31.8
    return 0.439 * waist + 0.221 * age - 9.4


def lean_waist_triceps_age_bf_percent(
    sex: object,
    waist_cm: object,
    triceps_skinfold_mm: object,
    age_years: object,
) -> Value:
    """Lean, Han & Deurenberg (1996), waist + triceps skinfold + age.

    Men: 0.353*waist + 0.756*triceps + 0.235*age - 26.4.
    Women: 0.232*waist + 0.657*triceps + 0.215*age - 5.5.
    """
    sex_norm = normalize_sex(sex)
    waist = positive("waist_cm", waist_cm)
    triceps = non_negative("triceps_skinfold_mm", triceps_skinfold_mm)
    age = non_negative("age_years", age_years)
    if sex_norm is None or waist is None or triceps is None or age is None:
        return None
    if sex_norm == "male":
        return 0.353 * waist + 0.756 * triceps + 0.235 * age - 26.4
    return 0.232 * waist + 0.657 * triceps + 0.215 * age - 5.5


def deurenberg_adult_bf_percent(
    sex: object, bmi_kg_m2_value: object, age_years: object
) -> Value:
    """Deurenberg et al. (1991) adult: 1.20*BMI + 0.23*age - 10.8*sex - 5.4.

    sex = 1 men, 0 women. The child equation is not implemented; the
    target population is adults.
    """
    sex_norm = normalize_sex(sex)
    bmi = positive("bmi_kg_m2", bmi_kg_m2_value)
    age = non_negative("age_years", age_years)
    if sex_norm is None or bmi is None or age is None:
        return None
    sex_code = 1.0 if sex_norm == "male" else 0.0
    return 1.20 * bmi + 0.23 * age - 10.8 * sex_code - 5.4


def nagamine_suzuki_bf_percent(
    sex: object,
    triceps_skinfold_mm: object,
    subscapular_skinfold_mm: object,
) -> Value:
    """Nagamine & Suzuki (1964) density + Brozek (1963) conversion.

    S = triceps + subscapular (mm). Men: D = 1.0913 - 0.00116*S.
    Women: D = 1.0897 - 0.00133*S.
    """
    sex_norm = normalize_sex(sex)
    triceps = non_negative("triceps_skinfold_mm", triceps_skinfold_mm)
    subscapular = non_negative("subscapular_skinfold_mm", subscapular_skinfold_mm)
    if sex_norm is None or triceps is None or subscapular is None:
        return None
    total = triceps + subscapular
    if sex_norm == "male":
        density = 1.0913 - 0.00116 * total
    else:
        density = 1.0897 - 0.00133 * total
    return _brozek_bf_percent(density)


def tahara_men_bf_percent(
    sex: object,
    triceps_skinfold_mm: object,
    subscapular_skinfold_mm: object,
    abdominal_skinfold_mm: object,
    age_years: object,
) -> Value:
    """Tahara et al. (1995) men's equation E + Brozek (1963) conversion.

    D = 1.09556 - 0.00062*(triceps + subscapular + abdominal)
    - 0.00028*age. Men only: ``None`` for women (the women's
    coefficients are unverified in code/baselines) and for missing or
    non-binary sex.
    """
    if normalize_sex(sex) != "male":
        return None
    triceps = non_negative("triceps_skinfold_mm", triceps_skinfold_mm)
    subscapular = non_negative("subscapular_skinfold_mm", subscapular_skinfold_mm)
    abdominal = non_negative("abdominal_skinfold_mm", abdominal_skinfold_mm)
    age = non_negative("age_years", age_years)
    if triceps is None or subscapular is None or abdominal is None or age is None:
        return None
    density = (
        1.09556
        - 0.00062 * (triceps + subscapular + abdominal)
        - 0.00028 * age
    )
    return _brozek_bf_percent(density)


def upper_arm_fat_area_cm2(
    upper_arm_circ_cm: object, triceps_skinfold_mm: object
) -> Value:
    """Upper-arm fat area (Frisancho 1981) in cm^2; shell annulus area."""
    return shell_area_cm2(upper_arm_circ_cm, triceps_skinfold_mm)


def estimate_difference_pct_points(
    first_percent: object, second_percent: object
) -> Value:
    """Signed difference of two BF% estimates, in percentage points."""
    first = as_float("first_percent", first_percent)
    second = as_float("second_percent", second_percent)
    if first is None or second is None:
        return None
    return first - second


def _estimates(row: Row) -> dict[str, Value]:
    waist = get(row, CIRCUMFERENCES["waist"])
    return {
        "rfm": relative_fat_mass_percent(get(row, SEX), get(row, HEIGHT), waist),
        "navy": us_navy_bf_percent(
            get(row, SEX),
            get(row, HEIGHT),
            get(row, CIRCUMFERENCES["neck"]),
            waist,
            get(row, CIRCUMFERENCES["hip"]),
        ),
        "lean_waist_age": lean_waist_age_bf_percent(
            get(row, SEX), waist, get(row, AGE)
        ),
        "lean_waist_triceps_age": lean_waist_triceps_age_bf_percent(
            get(row, SEX), waist, get(row, SKINFOLDS["triceps"]), get(row, AGE)
        ),
        "deurenberg": deurenberg_adult_bf_percent(
            get(row, SEX),
            bmi_kg_m2(get(row, WEIGHT), get(row, HEIGHT)),
            get(row, AGE),
        ),
        "nagamine_suzuki": nagamine_suzuki_bf_percent(
            get(row, SEX),
            get(row, SKINFOLDS["triceps"]),
            get(row, SKINFOLDS["subscapular"]),
        ),
        "tahara_men": tahara_men_bf_percent(
            get(row, SEX),
            get(row, SKINFOLDS["triceps"]),
            get(row, SKINFOLDS["subscapular"]),
            get(row, SKINFOLDS["abdominal"]),
            get(row, AGE),
        ),
    }


# Feature name / formula / sources per estimate id.
_ESTIMATE_SPECS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "rfm": (
        "relative_fat_mass_pct",
        "RFM (Woolcott & Bergman 2018): 64 - 20*height_cm/waist_circ_cm "
        "+ 12 if female (existing derived_index name)",
        (SEX, HEIGHT, CIRCUMFERENCES["waist"]),
    ),
    "navy": (
        "navy_bodyfat_pct",
        "US Navy (Hodgdon & Beckett 1984) density + Siri 1961; "
        "hip_buttock_circ_cm required for women only "
        "(existing derived_index name)",
        (
            SEX,
            HEIGHT,
            CIRCUMFERENCES["neck"],
            CIRCUMFERENCES["waist"],
            CIRCUMFERENCES["hip"],
        ),
    ),
    "lean_waist_age": (
        "lean_waist_age_bodyfat_pct",
        "Lean et al. 1996 waist+age (sex-specific linear, waist cm)",
        (SEX, CIRCUMFERENCES["waist"], AGE),
    ),
    "lean_waist_triceps_age": (
        "lean_waist_triceps_age_bodyfat_pct",
        "Lean et al. 1996 waist+triceps skinfold+age (sex-specific linear)",
        (SEX, CIRCUMFERENCES["waist"], SKINFOLDS["triceps"], AGE),
    ),
    "deurenberg": (
        "deurenberg_bodyfat_pct",
        "Deurenberg et al. 1991 adult: 1.20*BMI + 0.23*age_years "
        "- 10.8 if male - 5.4, BMI from weight_kg/height_cm "
        "(existing derived_index name)",
        (SEX, WEIGHT, HEIGHT, AGE),
    ),
    "nagamine_suzuki": (
        "nagamine_suzuki_bodyfat_pct",
        "Nagamine & Suzuki 1964 density (triceps+subscapular) "
        "+ Brozek 1963 conversion",
        (SEX, SKINFOLDS["triceps"], SKINFOLDS["subscapular"]),
    ),
    "tahara_men": (
        "tahara_men_bodyfat_pct",
        "Tahara et al. 1995 men eq. E density "
        "(triceps+subscapular+abdominal, age) + Brozek 1963; men only",
        (
            SEX,
            SKINFOLDS["triceps"],
            SKINFOLDS["subscapular"],
            SKINFOLDS["abdominal"],
            AGE,
        ),
    ),
}


def _build_features() -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = []
    for estimate_id in ESTIMATE_IDS:
        name, formula, sources = _ESTIMATE_SPECS[estimate_id]
        specs.append(
            FeatureSpec(
                name=name,
                family=FAMILY,
                formula=formula,
                unit="percent",
                sources=sources,
                compute=lambda row, e=estimate_id: _estimates(row)[e],
            )
        )
    arm_var = CIRCUMFERENCES["upper_arm"]
    triceps_var = SKINFOLDS["triceps"]
    specs.append(
        FeatureSpec(
            name="upper_arm_fat_area_cm2",
            family=FAMILY,
            formula=(
                f"Frisancho 1981: {arm_var} * ({triceps_var}/10) / 2 "
                f"- pi * ({triceps_var}/10)^2 / 4 "
                f"(= shell_area_upper_arm_cm2)"
            ),
            unit="cm2",
            sources=(arm_var, triceps_var),
            compute=lambda row: upper_arm_fat_area_cm2(
                get(row, arm_var), get(row, triceps_var)
            ),
        )
    )
    for first, second in combinations(ESTIMATE_IDS, 2):
        first_name = _ESTIMATE_SPECS[first][0]
        second_name = _ESTIMATE_SPECS[second][0]
        sources = tuple(
            dict.fromkeys(_ESTIMATE_SPECS[first][2] + _ESTIMATE_SPECS[second][2])
        )
        specs.append(
            FeatureSpec(
                name=f"{first}_minus_{second}_pct_points",
                family=FAMILY,
                formula=f"{first_name} - {second_name}",
                unit="percentage points",
                sources=sources,
                compute=lambda row, a=first, b=second: (
                    estimate_difference_pct_points(
                        _estimates(row)[a], _estimates(row)[b]
                    )
                ),
            )
        )
    return tuple(specs)


FEATURES: tuple[FeatureSpec, ...] = _build_features()
