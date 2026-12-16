"""Sex-normalized variant specification (unit P8b).

Generalizes the P8 sex-normalized hip ratio to every canonical
candidate feature whose distribution is shifted by sex, per the
"Sex-normalized features generally" section of
``research/feature-engineering/feature-candidates.md`` (user
clarification 2026-12-16): circumference ratios, skinfolds, shell
fractions, density proxies, and classical estimates each get a
variant

* ``z_sex_<feature> = (feature - mean_ref) / sd_ref`` on raw scale, or
* ``z_sex_log_<feature> = (ln(feature) - mean_ref(ln feature)) /
  sd_ref(ln feature)`` on log scale,

where the reference is sex, optionally sex x age band, estimated on
the training fold only (see
:mod:`bodyfat_processed_features.standardizer` for the fit/transform
contract and fallback chain). Variants are computed at transform
time and are never stored in the feature parquet.

Eligibility rules (applied to ``p1-canonical-registry.csv``, 247 rows;
195 ``canonical`` + 14 ``canonical_intermediate`` = the 209 canonical
names):

* ``registry_status`` must be ``canonical``. Intermediates (shell
  areas, core circumferences) are inputs to candidate features, not
  candidates; legacy/unresolved/duplicate-merged/rejected rows are
  not canonical candidates.
* Family must be ``shape_ratio``, ``skinfold_transform``,
  ``density_proxy``, or ``classical_formula``; shell fractions (in
  ``skinfold_transform`` in the registry) and the two shell-core
  pinch circumference/height ratios (``geometric_volume``) are
  included explicitly as the shell category. ``age_transform`` is
  excluded (age is the optional banding variable, not a
  sex-shifted measurement), and the remaining ``geometric_volume``
  features are excluded (absolute areas/volumes in cm^2/cm^3 carry
  body size itself; their dimensionless counterparts are the shape
  ratios and shell fractions already included).
* Labelled coverage must not be ``n = 0``. The single included
  feature with unmeasured (blank) coverage is
  ``weight_over_trunk_segment_volume_g_cm3``, added by P8 itself.
* Already sex-normalized features are excluded
  (``z_log_waist_hip_ratio``; its base ``waist_hip_ratio`` is
  included, and the P8 name remains as the legacy alias).
* A ``log_`` canonical whose non-log counterpart is also canonical
  is not a separate base: the log form is the *scale* of the
  variant, so e.g. ``log_waist_height_ratio`` is covered by
  ``z_sex_log_waist_height_ratio`` from base ``waist_height_ratio``.
  A ``log_`` canonical with no non-log counterpart (single-site log
  skinfolds) is a base on raw scale, since it is already on log
  scale; its variant name still reads ``z_sex_log_...``.
* BMI and ponderal forms are excluded even though they sit in
  ``density_proxy``: the processed condition excludes BMI forms, and
  sex-normalizing one does not cure that.

Scale rule: ratio-like, strictly positive, right-skewed quantities
(circumference ratios, skinfold sums/ratios, shell-to-core ratio,
density proxies) use log scale, so the z-score measures relative
deviation and is invariant to the unit factor of the base. Signed
quantities (differences over height, classical-estimate
differences), bounded fractions (shell fraction in [0, 1]), already
log-transformed bases, and classical estimates on their calibrated
percent/density scale use raw scale.

This module is the specification only: pure data, no statistics.
The same specification is emitted as
``sex_normalized_variants.csv`` next to this module so the P1
registry amendment can ingest it mechanically; a test asserts the
CSV and this module agree row for row.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

__all__ = [
    "NormalizedVariantSpec",
    "SEX_NORMALIZED_VARIANTS",
    "SEX_NORMALIZED_BASE_FEATURES",
    "SEX_NORMALIZED_VARIANT_NAMES",
    "get_normalized_variant",
]

_LOG_RATIO = (
    "Positive ratio-like quantity; log scale makes the z-score a "
    "relative deviation and invariant to unit factors."
)
_RAW_SIGNED = (
    "Signed difference that can be zero or negative; log scale is "
    "undefined, so raw scale."
)
_RAW_FRACTION = (
    "Bounded fraction in [0, 1]; raw scale (the log-odds form is "
    "the shell-to-core ratio variant)."
)
_RAW_ALREADY_LOG = (
    "Base is already a log transform with no non-log canonical "
    "counterpart; raw scale avoids a double log."
)
_RAW_CLASSICAL = (
    "Classical estimate on its calibrated percent/density scale, "
    "which can reach zero or below; raw scale."
)
_LOG_DENSITY = (
    "Positive, right-skewed density proxy; log scale makes the "
    "z-score a relative deviation."
)
_LOG_SKINFOLD = (
    "Positive, right-skewed skinfold quantity; log scale makes "
    "the z-score a relative deviation."
)

_SEX_CONDITIONED_NOTE = (
    "Base formula already conditions on sex (sex-specific "
    "coefficients or an explicit sex term); the variant removes "
    "the remaining within-sex level/scale difference and is a "
    "separate ablation arm from the raw estimate."
)


@dataclass(frozen=True)
class NormalizedVariantSpec:
    """One sex-normalized variant of one canonical base feature."""

    base_feature: str
    scale: str  # "raw" or "log"
    family: str  # registry family of the base feature
    category: str  # shape_ratio / skinfold / shell_fraction / ...
    registry_canonical_name: str
    coverage_n_labelled: Optional[int]  # None = unmeasured in registry
    base_uses_sex: bool
    package_derived_name: Optional[str]
    derived_value_factor: float
    scale_rationale: str
    notes: str = ""

    @property
    def variant_name(self) -> str:
        if self.scale == "log":
            return f"z_sex_log_{self.base_feature}"
        return f"z_sex_{self.base_feature}"


def _spec(
    base: str,
    scale: str,
    family: str,
    category: str,
    coverage: Optional[int],
    rationale: str,
    *,
    base_uses_sex: bool = False,
    package_derived_name: Optional[str] = None,
    derived_value_factor: float = 1.0,
    notes: str = "",
) -> NormalizedVariantSpec:
    return NormalizedVariantSpec(
        base_feature=base,
        scale=scale,
        family=family,
        category=category,
        registry_canonical_name=base,
        coverage_n_labelled=coverage,
        base_uses_sex=base_uses_sex,
        package_derived_name=package_derived_name,
        derived_value_factor=derived_value_factor,
        scale_rationale=rationale,
        notes=notes,
    )


# Circumference/height ratios (shape_ratio). The package derives
# these itself; hip uses the package's shorter derived name.
_HEIGHT_RATIOS: tuple[tuple[str, int, Optional[str]], ...] = (
    ("neck_height_ratio", 252, "neck_height_ratio"),
    ("chest_height_ratio", 252, "chest_height_ratio"),
    ("waist_height_ratio", 25797, "waist_height_ratio"),
    ("abdomen_height_ratio", 252, "abdomen_height_ratio"),
    ("hip_buttock_height_ratio", 2684, "hip_height_ratio"),
    ("upper_arm_height_ratio", 26131, "upper_arm_height_ratio"),
    ("forearm_height_ratio", 252, "forearm_height_ratio"),
    ("wrist_height_ratio", 252, "wrist_height_ratio"),
    ("thigh_height_ratio", 14318, "thigh_height_ratio"),
    ("knee_height_ratio", 252, "knee_height_ratio"),
    ("calf_height_ratio", 14117, "calf_height_ratio"),
    ("ankle_height_ratio", 252, "ankle_height_ratio"),
)

# Circumference/circumference ratios (shape_ratio).
_PAIR_RATIOS: tuple[tuple[str, int, Optional[str], str], ...] = (
    (
        "waist_hip_ratio",
        2427,
        "waist_hip_ratio",
        "Generalized form of the P8 feature; z_log_waist_hip_ratio "
        "is the legacy alias of this variant.",
    ),
    ("waist_upper_arm_ratio", 25839, None, ""),
    ("waist_thigh_ratio", 14081, None, ""),
    ("upper_arm_thigh_ratio", 14365, None, ""),
    ("calf_thigh_ratio", 14113, None, ""),
)

# Signed differences over height (shape_ratio), raw scale.
_DIFFERENCES_OVER_HEIGHT: tuple[tuple[str, int], ...] = (
    ("waist_minus_hip_buttock_over_height", 2425),
    ("waist_minus_upper_arm_over_height", 25780),
    ("waist_minus_thigh_over_height", 14027),
    ("upper_arm_minus_thigh_over_height", 14309),
    ("calf_minus_thigh_over_height", 14057),
)

# Skinfold transforms. Single-site log skinfolds are bases on raw
# scale (already logged); sums and ratios are positive and skewed.
_SKINFOLDS: tuple[tuple[str, str, int, str], ...] = (
    ("log_skinfold_triceps_mm", "raw", 13386, _RAW_ALREADY_LOG),
    ("log_skinfold_subscapular_mm", "raw", 12013, _RAW_ALREADY_LOG),
    ("skinfold_sum_triceps_subscapular_mm", "log", 11695, _LOG_SKINFOLD),
    ("subscapular_triceps_skinfold_ratio", "log", 11695, _LOG_RATIO),
    ("skinfold_triceps_over_upper_arm_circ_ratio", "log", 13382, _LOG_RATIO),
    ("skinfold_subscapular_over_waist_circ_ratio", "log", 11974, _LOG_RATIO),
)

# Shell fractions and shell-to-core ratios (skinfold_transform in
# the registry), plus shell-core pinch ratios (geometric_volume).
_SHELL: tuple[tuple[str, str, str, int, str], ...] = (
    (
        "shell_fraction_upper_arm",
        "raw",
        "skinfold_transform",
        13382,
        _RAW_FRACTION,
    ),
    (
        "shell_to_core_area_ratio_upper_arm",
        "log",
        "skinfold_transform",
        13382,
        "Positive ratio; log scale is the log-odds (logit) of the "
        "shell fraction.",
    ),
    ("shell_fraction_waist", "raw", "skinfold_transform", 11974, _RAW_FRACTION),
    (
        "shell_to_core_area_ratio_waist",
        "log",
        "skinfold_transform",
        11974,
        "Positive ratio; log scale is the log-odds (logit) of the "
        "shell fraction.",
    ),
    (
        "shell_core_circ_upper_arm_pinch_height_ratio",
        "log",
        "geometric_volume",
        13319,
        _LOG_RATIO,
    ),
    (
        "shell_core_circ_waist_pinch_height_ratio",
        "log",
        "geometric_volume",
        11930,
        _LOG_RATIO,
    ),
)

# Density proxies. BMI/ponderal forms excluded (see module
# docstring); the waist density's package derived name is the
# kg/cm3 form, exactly 1e-6 of the registry kg/m3 form.
_DENSITIES: tuple[tuple[str, Optional[int], Optional[str], float, str], ...] = (
    ("weight_waist_index_kg_m2", 25845, None, 1.0, ""),
    (
        "weight_waist_height_density_kg_m3",
        25787,
        "weight_over_waist_circ2_height_kg_cm3",
        1e6,
        "Package derived name is the kg/cm3 form; factor 1e6 "
        "restores the registry kg/m3 scale (immaterial on log "
        "scale, kept so stored reference means are in registry "
        "units).",
    ),
    (
        "weight_over_segment_volume_sum_one_sided_4seg_g_cm3",
        14004,
        None,
        1.0,
        "",
    ),
    (
        "weight_over_trunk_segment_volume_g_cm3",
        None,
        "weight_over_trunk_segment_volume_g_cm3",
        1.0,
        "Coverage unmeasured in the registry (blank, not n=0); "
        "feature added by P8.",
    ),
)

# Classical estimates and their pairwise differences. All bases
# condition on sex inside the formula; see _SEX_CONDITIONED_NOTE.
_CLASSICAL_ESTIMATES: tuple[tuple[str, int], ...] = (
    ("relative_fat_mass_pct", 25797),
    ("lean_waist_age_bodyfat_pct", 25856),
    ("lean_waist_triceps_age_bodyfat_pct", 13333),
    ("deurenberg_bodyfat_pct", 26192),
    ("nagamine_suzuki_density_g_ml", 11695),
    ("nagamine_suzuki_bodyfat_pct", 11695),
)

_CLASSICAL_DIFFS: tuple[tuple[str, int], ...] = (
    ("diff_rfm_minus_lean_waist_age_pct", 25797),
    ("diff_rfm_minus_lean_waist_triceps_age_pct", 13278),
    ("diff_rfm_minus_deurenberg_pct", 25787),
    ("diff_rfm_minus_nagamine_suzuki_pct", 11612),
    ("diff_lean_waist_age_minus_lean_waist_triceps_age_pct", 13333),
    ("diff_lean_waist_age_minus_deurenberg_pct", 25787),
    ("diff_lean_waist_age_minus_nagamine_suzuki_pct", 11656),
    ("diff_lean_waist_triceps_age_minus_deurenberg_pct", 13274),
    ("diff_lean_waist_triceps_age_minus_nagamine_suzuki_pct", 11656),
    ("diff_deurenberg_minus_nagamine_suzuki_pct", 11643),
)


def _build_variants() -> tuple[NormalizedVariantSpec, ...]:
    specs: list[NormalizedVariantSpec] = []
    for base, coverage, derived_name in _HEIGHT_RATIOS:
        specs.append(
            _spec(
                base,
                "log",
                "shape_ratio",
                "shape_ratio",
                coverage,
                _LOG_RATIO,
                package_derived_name=derived_name,
            )
        )
    for base, coverage, derived_name, notes in _PAIR_RATIOS:
        specs.append(
            _spec(
                base,
                "log",
                "shape_ratio",
                "shape_ratio",
                coverage,
                _LOG_RATIO,
                package_derived_name=derived_name,
                notes=notes,
            )
        )
    for base, coverage in _DIFFERENCES_OVER_HEIGHT:
        specs.append(
            _spec(
                base,
                "raw",
                "shape_ratio",
                "shape_ratio",
                coverage,
                _RAW_SIGNED,
            )
        )
    for base, scale, coverage, rationale in _SKINFOLDS:
        specs.append(
            _spec(
                base,
                scale,
                "skinfold_transform",
                "skinfold_transform",
                coverage,
                rationale,
            )
        )
    for base, scale, family, coverage, rationale in _SHELL:
        category = (
            "shell_fraction"
            if family == "skinfold_transform"
            else "shell_core_ratio"
        )
        specs.append(
            _spec(base, scale, family, category, coverage, rationale)
        )
    for base, coverage, derived_name, factor, notes in _DENSITIES:
        specs.append(
            _spec(
                base,
                "log",
                "density_proxy",
                "density_proxy",
                coverage,
                _LOG_DENSITY,
                package_derived_name=derived_name,
                derived_value_factor=factor,
                notes=notes,
            )
        )
    for base, coverage in _CLASSICAL_ESTIMATES:
        specs.append(
            _spec(
                base,
                "raw",
                "classical_formula",
                "classical_formula",
                coverage,
                _RAW_CLASSICAL,
                base_uses_sex=True,
                notes=_SEX_CONDITIONED_NOTE,
            )
        )
    for base, coverage in _CLASSICAL_DIFFS:
        specs.append(
            _spec(
                base,
                "raw",
                "classical_formula",
                "classical_formula",
                coverage,
                _RAW_SIGNED,
                base_uses_sex=True,
                notes=_SEX_CONDITIONED_NOTE,
            )
        )
    names = [spec.variant_name for spec in specs]
    if len(set(names)) != len(names):  # pragma: no cover - spec guard
        raise AssertionError("duplicate sex-normalized variant names")
    bases = [spec.base_feature for spec in specs]
    if len(set(bases)) != len(bases):  # pragma: no cover - spec guard
        raise AssertionError("duplicate sex-normalized base features")
    return tuple(specs)


SEX_NORMALIZED_VARIANTS: tuple[NormalizedVariantSpec, ...] = _build_variants()
SEX_NORMALIZED_BASE_FEATURES: tuple[str, ...] = tuple(
    spec.base_feature for spec in SEX_NORMALIZED_VARIANTS
)
SEX_NORMALIZED_VARIANT_NAMES: tuple[str, ...] = tuple(
    spec.variant_name for spec in SEX_NORMALIZED_VARIANTS
)

_BY_BASE: dict[str, NormalizedVariantSpec] = {
    spec.base_feature: spec for spec in SEX_NORMALIZED_VARIANTS
}


def get_normalized_variant(base_feature: str) -> NormalizedVariantSpec:
    """Specification for ``base_feature``; ``KeyError`` if ineligible."""
    try:
        return _BY_BASE[base_feature]
    except KeyError:
        raise KeyError(
            f"{base_feature!r} has no sex-normalized variant; "
            f"eligible bases are SEX_NORMALIZED_BASE_FEATURES"
        ) from None
