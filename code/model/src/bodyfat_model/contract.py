"""Input contract: T11 pooled wide Parquet -> model arrays.

Contract (schema.md sections 1, 4, 5, 7):

* One row per person (``record_kind = individual``; aggregate cells are
  excluded from row-level training, schema section 12).
* One column per schema variable, plus ``<variable>__status`` (int) for every
  measurement/label variable. Status codes: 0 observed, 1 structural,
  2 measured-missing, 3 not-applicable, 5 eligibility-excluded, 6 qc-rejected,
  7 not-computable, 9 source-imputed, 10 unknown-missing.
* A value is usable iff its status is 0. Any non-zero status forces the value
  to missing here, whatever the cell contains: imputed values are never
  treated as measured (status 9 included).
* Missing columns are allowed everywhere: an absent column is structural
  missingness for every row. This is what makes inference on an arbitrary
  measured subset (down to waist + height + sex + age, or less) well defined.
  A missing ``__status`` column is inferred (value present -> 0, absent -> 10).
* ``dataset_id`` / cycle / device / protocol / record id / survey weight are
  calibration or audit fields, never features. They are read only to build
  calibration-group keys and (optionally) survey weights.
* Population covariates (sex, age, country; ancestry only behind a flag) are
  ordinary inference-time inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import HEADS, HeadSpec, ModelConfig

STATUS_OBSERVED = 0
STATUS_STRUCTURAL = 1
STATUS_MEASURED_MISSING = 2
STATUS_NOT_APPLICABLE = 3
STATUS_ELIGIBILITY = 5
STATUS_QC_REJECTED = 6
STATUS_NOT_COMPUTABLE = 7
STATUS_SOURCE_IMPUTED = 9
STATUS_UNKNOWN = 10
VALID_STATUS = {0, 1, 2, 3, 5, 6, 7, 9, 10}

# Missing-state buckets for the NN missing token. The distinction that matters
# most (schema section 4) is structural vs measured-missing vs not-applicable;
# the remaining codes share one "other missing" token per variable.
STATE_BUCKETS = ("observed", "structural", "measured_missing",
                 "not_applicable", "other_missing")


def status_bucket(status: np.ndarray) -> np.ndarray:
    bucket = np.full(status.shape, 4, dtype=np.int64)
    bucket[status == STATUS_OBSERVED] = 0
    bucket[status == STATUS_STRUCTURAL] = 1
    bucket[status == STATUS_MEASURED_MISSING] = 2
    bucket[status == STATUS_NOT_APPLICABLE] = 3
    return bucket


# --------------------------------------------------------------------------
# Feature specification. Group names are the masked-panel augmentation units.
# --------------------------------------------------------------------------

NUMERIC_GROUPS: dict[str, list[str]] = {
    "population": ["age_years"],
    "core": ["height_cm", "weight_kg", "sitting_height_cm"],
    "circumference": [
        "neck_circ_cm", "shoulder_circ_cm", "chest_circ_cm",
        "bust_top_circ_cm", "underbust_circ_cm", "waist_circ_cm",
        "abdomen_circ_cm", "hip_buttock_circ_cm", "upper_arm_circ_cm",
        "forearm_circ_cm", "wrist_circ_cm", "thigh_circ_cm", "knee_circ_cm",
        "calf_circ_cm", "ankle_circ_cm", "head_circ_cm",
    ],
    "length_breadth_depth": [
        "upper_arm_length_cm", "arm_length_cm", "forearm_length_cm",
        "leg_length_cm", "thigh_length_cm", "shank_length_cm",
        "trunk_length_cm", "shoulder_breadth_cm", "hip_breadth_cm",
        "abdominal_depth_cm", "chest_depth_cm",
    ],
    "skinfold": [
        "skinfold_triceps_mm", "skinfold_biceps_mm",
        "skinfold_subscapular_mm", "skinfold_suprailiac_mm",
        "skinfold_abdominal_mm", "skinfold_thigh_mm", "skinfold_calf_mm",
        "skinfold_chest_pectoral_mm", "skinfold_midaxillary_mm",
    ],
    "ultrasound": [
        "us_subcut_fat_abdomen_mm", "us_subcut_fat_upper_arm_mm",
        "us_subcut_fat_thigh_mm", "us_subcut_fat_calf_mm",
        "us_muscle_abdomen_mm", "us_muscle_upper_arm_mm",
        "us_muscle_thigh_mm", "us_muscle_calf_mm",
    ],
    # Bra interval bounds are features as bounds, never midpoints written
    # into bust/underbust columns (schema section 8).
    "breast": [
        "bra_band_nominal_cm", "bra_under_lo_cm", "bra_under_hi_cm",
        "bra_cup_diff_lo_cm", "bra_cup_diff_hi_cm", "bust_diff_cm",
        "breast_volume_est_ml", "breast_mass_est_kg",
        "breast_fat_mass_est_kg",
    ],
    "bia": [
        "bia_resistance_ohm", "bia_reactance_ohm", "bia_frequency_khz",
        "bia_device_bodyfat_pct",
    ],
    "derived_shell": [
        "shell_core_circ_upper_arm_cm", "shell_area_upper_arm_cm2",
        "shell_fraction_upper_arm",
        "shell_core_circ_waist_cm", "shell_area_waist_cm2",
        "shell_fraction_waist",
        "shell_core_circ_thigh_cm", "shell_area_thigh_cm2",
        "shell_fraction_thigh",
        "shell_core_circ_calf_cm", "shell_area_calf_cm2",
        "shell_fraction_calf",
        "shell_core_circ_forearm_cm", "shell_area_forearm_cm2",
        "shell_fraction_forearm",
        "shell_total_area_cm2",
        "segment_volume_upper_arm_cm3", "segment_shell_volume_upper_arm_cm3",
        "segment_volume_thigh_cm3", "segment_shell_volume_thigh_cm3",
        "segment_volume_calf_cm3", "segment_shell_volume_calf_cm3",
        "segment_volume_trunk_cm3", "segment_shell_volume_trunk_cm3",
        "shell_mass_est_kg",
    ],
    # arm_fat_area_cm2 / corrected_arm_muscle_circ_cm are aliases of shell
    # features; schema says use one, not both, so they are excluded here.
    "derived_index": [
        "bmi_kg_m2", "waist_height_ratio", "waist_hip_ratio",
        "relative_fat_mass_pct", "navy_bodyfat_pct",
        "deurenberg_bodyfat_pct", "skinfold_sum_mm",
    ],
}

# Closed vocabularies from variables.csv. country_of_measurement is open
# (ISO alpha-2); its vocabulary is learned at fit time, unseen -> unknown.
CATEGORICAL_GROUPS: dict[str, dict[str, list[str] | None]] = {
    "population": {
        "sex_recorded": ["female", "male", "intersex_or_other", "unknown"],
        "country_of_measurement": None,  # learned
        "athlete_status": ["general_population", "military",
                           "competitive_athlete", "unknown"],
        "menopausal_status": ["pre", "peri", "post", "unknown",
                              "not_applicable"],
        "ancestry_ethnicity_harmonised": [
            "east_asian", "south_asian", "southeast_asian",
            "european_ancestry", "african_ancestry", "hispanic_latino_any",
            "mixed_or_other", "unknown"],
    },
    "method_site": {
        "height_method": ["stadiometer", "self_reported", "scan_derived",
                          "unknown"],
        "weight_method": ["scale_measured", "self_reported", "unknown"],
        "waist_site_code": ["iliac_crest", "midpoint_rib_iliac",
                            "umbilical_omphalion", "natural_minimum",
                            "scan_derived_level_unknown", "unknown"],
        "hip_site_code": ["max_buttock", "trochanter_level",
                          "scan_derived_level_unknown", "unknown"],
        "chest_site_code": ["axilla", "nipple_line", "xiphoid",
                            "bust_top_fullest", "scan_derived_level_unknown",
                            "unknown"],
        "neck_site_code": ["below_larynx", "mid_neck", "unknown"],
        "upper_arm_site_code": ["midpoint_relaxed", "flexed_max",
                                "scan_derived_level_unknown", "unknown"],
        "thigh_site_code": ["proximal_below_gluteal", "mid_thigh",
                            "distal_above_knee", "scan_derived_level_unknown",
                            "unknown"],
        "calf_site_code": ["maximal", "mid_calf",
                           "scan_derived_level_unknown", "unknown"],
        "circumference_method": ["tape_measured", "scan_derived_3d",
                                 "self_measured_tape", "unknown"],
        "measurement_side": ["right", "left", "both_mean", "unknown"],
        "skinfold_caliper_type": ["holtain", "lange", "harpenden",
                                  "plastic_self", "unknown"],
        "breast_representation": ["measured_top_under", "bra_size_interval",
                                  "both", "none", "not_applicable"],
        "bra_system": ["JP", "EU", "UK", "US", "unknown"],
        "bra_cup_label": ["AA", "A", "B", "C", "D", "E", "F", "G", "H", "I",
                          "J", "K", "other"],
        "breast_est_method": ["t08_formula_id", "interval_midpoint_t08",
                              "unknown"],
        "shell_input_family_upper_arm": ["pinch", "ultrasound", "none"],
        "shell_input_family_waist": ["pinch", "ultrasound", "none"],
        "shell_input_family_thigh": ["pinch", "ultrasound", "none"],
        "shell_input_family_calf": ["pinch", "ultrasound", "none"],
        "shell_input_family_forearm": ["pinch", "ultrasound", "none"],
        "segment_length_source": ["measured", "height_derived", "mixed",
                                  "none"],
    },
}

# Breast separation: the breast model is kept separate from body-fat
# training, so the breast group, the bust/underbust circumferences, and the
# breast provenance categoricals are excluded from the feature spec unless
# explicitly opted in (see build_feature_spec). breast_fat_mass_est_kg is
# additionally label-construction-adjacent for the breast-excluded head.
BREAST_CIRCUMFERENCE_VARS = ("bust_top_circ_cm", "underbust_circ_cm")
BREAST_CAT_VARS = ("breast_representation", "bra_system", "bra_cup_label",
                   "breast_est_method")

# Direct source variables of every derived / provenance feature in the spec
# above (N5 dependency graph, existing-feature rows). Masking propagates a
# dropped source variable or group to every feature transitively depending
# on it, so a masked panel never retains a derivative from which the dropped
# measurement is recoverable (e.g. waist_circ_cm -> waist_height_ratio,
# relative_fat_mass_pct, navy_bodyfat_pct, waist shell features).
# Alternative-input features (pinch XOR ultrasound thickness, measured XOR
# height-derived segment length, measured bust XOR bra interval) list every
# alternative source: dropping any one drops the feature, which is
# conservative on rows fed by the kept alternative. Sum-of-available
# features (skinfold_sum_mm, shell_total_area_cm2) list every contributing
# site, since their value encodes the contributing set. Unconfirmed inputs
# are listed in comments; where a source is not identifiable the feature is
# still covered at group level by masking's companion rules.
_SHELL_SOURCES: dict[str, tuple[str, ...]] = {
    "upper_arm": ("upper_arm_circ_cm", "skinfold_triceps_mm",
                  "us_subcut_fat_upper_arm_mm"),
    # Waist pinch site is unconfirmed (suprailiac/abdominal/subscapular
    # proxy); all three are listed so no candidate source leaks.
    "waist": ("waist_circ_cm", "skinfold_suprailiac_mm",
              "skinfold_abdominal_mm", "skinfold_subscapular_mm",
              "us_subcut_fat_abdomen_mm"),
    "thigh": ("thigh_circ_cm", "skinfold_thigh_mm",
              "us_subcut_fat_thigh_mm"),
    "calf": ("calf_circ_cm", "skinfold_calf_mm", "us_subcut_fat_calf_mm"),
    # No forearm skinfold/ultrasound variable exists in the contract, so the
    # forearm thickness source is not identifiable; circumference only.
    "forearm": ("forearm_circ_cm",),
}
_SEGMENT_SOURCES: dict[str, tuple[str, ...]] = {
    "upper_arm": ("upper_arm_circ_cm", "upper_arm_length_cm", "height_cm"),
    "thigh": ("thigh_circ_cm", "thigh_length_cm", "height_cm"),
    "calf": ("calf_circ_cm", "shank_length_cm", "height_cm"),
    # Trunk frustum endpoints unconfirmed (waist-hip vs waist-chest); both
    # endpoint circumferences are listed.
    "trunk": ("waist_circ_cm", "hip_buttock_circ_cm", "chest_circ_cm",
              "trunk_length_cm", "height_cm"),
}
_SEGMENT_THICKNESS: dict[str, tuple[str, ...]] = {
    "upper_arm": ("skinfold_triceps_mm", "us_subcut_fat_upper_arm_mm"),
    "thigh": ("skinfold_thigh_mm", "us_subcut_fat_thigh_mm"),
    "calf": ("skinfold_calf_mm", "us_subcut_fat_calf_mm"),
    "trunk": ("skinfold_subscapular_mm", "skinfold_abdominal_mm",
              "us_subcut_fat_abdomen_mm"),
}

FEATURE_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    # derived_index
    "bmi_kg_m2": ("weight_kg", "height_cm"),
    "waist_height_ratio": ("waist_circ_cm", "height_cm"),
    "waist_hip_ratio": ("waist_circ_cm", "hip_buttock_circ_cm"),
    "relative_fat_mass_pct": ("sex_recorded", "height_cm", "waist_circ_cm"),
    # Hip term is sex-conditional (female formula); listed unconditionally.
    "navy_bodyfat_pct": ("sex_recorded", "height_cm", "neck_circ_cm",
                         "waist_circ_cm", "hip_buttock_circ_cm"),
    "deurenberg_bodyfat_pct": ("sex_recorded", "age_years", "bmi_kg_m2"),
    "skinfold_sum_mm": tuple(NUMERIC_GROUPS["skinfold"]),
    # breast group (interval bounds and estimate chain)
    "bra_under_lo_cm": ("bra_band_nominal_cm", "bra_system"),
    "bra_under_hi_cm": ("bra_band_nominal_cm", "bra_system"),
    "bra_cup_diff_lo_cm": ("bra_cup_label", "bra_system"),
    "bra_cup_diff_hi_cm": ("bra_cup_label", "bra_system"),
    "bust_diff_cm": BREAST_CIRCUMFERENCE_VARS,
    # Exact breast-volume formula inputs unconfirmed; measured top/under
    # and the bra interval are the alternative inputs.
    "breast_volume_est_ml": BREAST_CIRCUMFERENCE_VARS + (
        "bra_band_nominal_cm", "bra_system", "bra_cup_label"),
    "breast_mass_est_kg": ("breast_volume_est_ml",),
    "breast_fat_mass_est_kg": ("breast_mass_est_kg",),
    # Device estimate: algorithm inputs unconfirmed; entered age/sex/
    # height/weight are included conservatively alongside the BIA signals.
    "bia_device_bodyfat_pct": ("bia_resistance_ohm", "bia_reactance_ohm",
                               "bia_frequency_khz", "age_years",
                               "sex_recorded", "height_cm", "weight_kg"),
    # Provenance categoricals: the value records which inputs existed, so it
    # must drop with those inputs.
    "segment_length_source": ("upper_arm_length_cm", "thigh_length_cm",
                              "shank_length_cm", "trunk_length_cm",
                              "height_cm"),
    "breast_representation": BREAST_CIRCUMFERENCE_VARS + (
        "bra_band_nominal_cm", "bra_cup_label"),
    "breast_est_method": BREAST_CIRCUMFERENCE_VARS + (
        "bra_band_nominal_cm", "bra_system", "bra_cup_label"),
    # Method/site codes describe one measurement; dropping that measurement
    # drops its code (group-level companions in masking cover the rest).
    "height_method": ("height_cm",),
    "weight_method": ("weight_kg",),
    "waist_site_code": ("waist_circ_cm",),
    "hip_site_code": ("hip_buttock_circ_cm",),
    "chest_site_code": ("chest_circ_cm",),
    "neck_site_code": ("neck_circ_cm",),
    "upper_arm_site_code": ("upper_arm_circ_cm",),
    "thigh_site_code": ("thigh_circ_cm",),
    "calf_site_code": ("calf_circ_cm",),
    # Menopausal status (value and not-applicable state) identifies sex.
    "menopausal_status": ("sex_recorded",),
}
for _site, _sources in _SHELL_SOURCES.items():
    for _kind in ("shell_core_circ_{}_cm", "shell_area_{}_cm2",
                  "shell_fraction_{}"):
        FEATURE_DEPENDENCIES[_kind.format(_site)] = _sources
    # Thickness provenance for the site (forearm thickness unidentifiable;
    # covered by the derived_shell companion rule in masking).
    FEATURE_DEPENDENCIES[f"shell_input_family_{_site}"] = tuple(
        s for s in _sources if not s.endswith("_circ_cm"))
FEATURE_DEPENDENCIES["shell_total_area_cm2"] = tuple(
    f"shell_area_{site}_cm2" for site in _SHELL_SOURCES)
for _segment, _sources in _SEGMENT_SOURCES.items():
    FEATURE_DEPENDENCIES[f"segment_volume_{_segment}_cm3"] = _sources
    FEATURE_DEPENDENCIES[f"segment_shell_volume_{_segment}_cm3"] = (
        (f"segment_volume_{_segment}_cm3",) + _SEGMENT_THICKNESS[_segment])
FEATURE_DEPENDENCIES["shell_mass_est_kg"] = tuple(
    f"segment_shell_volume_{segment}_cm3" for segment in _SEGMENT_SOURCES)
del _site, _sources, _kind, _segment

# Never features (schema section 5). Asserted disjoint from the spec below.
FORBIDDEN_FEATURES = {
    "record_id", "dataset_id", "dataset_cycle_wave", "measurement_year",
    "record_kind", "source_variable_name", "device_id", "software_version",
    "protocol_version", "calibration_group_key", "survey_weight",
    "split_group_key", "ancestry_ethnicity_source_code",
    "pregnancy_status",  # eligibility/stratification, not an input
    "age_band_lo_years", "age_band_hi_years",
    "agg_n", "agg_variable", "agg_mean", "agg_sd", "agg_source_table",
    "other_dimension_cm", "other_dimension_code",
}


@dataclass
class FeatureSpec:
    """Concrete feature list for one fitted model (config-dependent)."""

    numeric_vars: list[str]
    numeric_group: dict[str, str]
    cat_vars: list[str]
    cat_group: dict[str, str]
    cat_vocab: dict[str, list[str]]  # plus implicit unseen index = len(vocab)

    @property
    def groups(self) -> list[str]:
        seen: list[str] = []
        for g in list(self.numeric_group.values()) + list(self.cat_group.values()):
            if g not in seen:
                seen.append(g)
        return seen


def build_feature_spec(config: ModelConfig,
                       country_vocab: list[str] | None = None,
                       include_breast: bool | None = None) -> FeatureSpec:
    """Concrete feature list for ``config``.

    Breast separation: the breast group, bust/underbust circumferences, and
    breast provenance categoricals are excluded unless opted in, because the
    breast model is separate from body-fat training. Opt in with
    ``include_breast=True`` here or an ``include_breast`` attribute on the
    config (explicit argument wins); the default is excluded.
    """
    if include_breast is None:
        include_breast = bool(getattr(config, "include_breast", False))
    numeric_vars: list[str] = []
    numeric_group: dict[str, str] = {}
    for group, variables in NUMERIC_GROUPS.items():
        if group == "bia" and not config.include_bia:
            continue
        if group == "breast" and not include_breast:
            continue
        if group in ("derived_shell", "derived_index") and not config.include_derived:
            continue
        for v in variables:
            if v in BREAST_CIRCUMFERENCE_VARS and not include_breast:
                continue
            numeric_vars.append(v)
            numeric_group[v] = group

    cat_vars: list[str] = []
    cat_group: dict[str, str] = {}
    cat_vocab: dict[str, list[str]] = {}
    for group, variables in CATEGORICAL_GROUPS.items():
        for v, vocab in variables.items():
            if v == "ancestry_ethnicity_harmonised" and not config.include_ancestry:
                continue
            if v in BREAST_CAT_VARS and not include_breast:
                continue
            cat_vars.append(v)
            cat_group[v] = group
            if vocab is None:  # country: learned, sorted for determinism
                cat_vocab[v] = sorted(country_vocab or [])
            else:
                cat_vocab[v] = list(vocab)

    overlap = FORBIDDEN_FEATURES & (set(numeric_vars) | set(cat_vars))
    if overlap:
        raise AssertionError(f"forbidden variables in feature spec: {overlap}")
    label_vars = {h.label_var for h in HEADS}
    if label_vars & (set(numeric_vars) | set(cat_vars)):
        raise AssertionError("label variable used as feature")
    # A derived feature without a dependency entry would leak its sources
    # under masked-panel augmentation; fail loudly instead of silently.
    undocumented = [v for v in numeric_vars
                    if numeric_group[v] in ("derived_shell", "derived_index",
                                            "breast")
                    and v not in FEATURE_DEPENDENCIES
                    and v != "bra_band_nominal_cm"]
    if undocumented:
        raise AssertionError(
            f"derived features without FEATURE_DEPENDENCIES: {undocumented}")
    return FeatureSpec(numeric_vars, numeric_group, cat_vars, cat_group, cat_vocab)


@dataclass
class PreparedData:
    """Model-ready arrays extracted from a wide frame."""

    spec: FeatureSpec
    numeric: np.ndarray          # (n, n_numeric) float, NaN = missing
    numeric_status: np.ndarray   # (n, n_numeric) int status codes
    cat_code: np.ndarray         # (n, n_cat) int, -1 = missing, len(vocab) = unseen
    cat_status: np.ndarray       # (n, n_cat) int
    labels: dict[str, np.ndarray] = field(default_factory=dict)       # raw scale
    label_mask: dict[str, np.ndarray] = field(default_factory=dict)   # trainable
    label_weight: dict[str, np.ndarray] = field(default_factory=dict)
    calibration_key: np.ndarray | None = None
    row_trainable: np.ndarray | None = None  # individual + adult policy
    age_years: np.ndarray | None = None
    record_id: np.ndarray | None = None
    issues: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return self.numeric.shape[0]

    def copy_inputs(self) -> "PreparedData":
        return PreparedData(
            spec=self.spec,
            numeric=self.numeric.copy(),
            numeric_status=self.numeric_status.copy(),
            cat_code=self.cat_code.copy(),
            cat_status=self.cat_status.copy(),
            labels=self.labels, label_mask=self.label_mask,
            label_weight=self.label_weight,
            calibration_key=self.calibration_key,
            row_trainable=self.row_trainable,
            age_years=self.age_years, record_id=self.record_id,
            issues=list(self.issues),
        )


def _status_column(df: pd.DataFrame, var: str, present: np.ndarray,
                   issues: list[str]) -> np.ndarray:
    col = f"{var}__status"
    if col not in df.columns:
        return np.where(present, STATUS_OBSERVED, STATUS_UNKNOWN).astype(np.int64)
    raw = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float).copy()
    status = np.where(np.isnan(raw), STATUS_UNKNOWN, raw).astype(np.int64)
    bad = ~np.isin(status, list(VALID_STATUS))
    if bad.any():
        issues.append(f"{col}: {int(bad.sum())} invalid status codes -> unknown")
        status[bad] = STATUS_UNKNOWN
    return status


def prepare(df: pd.DataFrame, spec: FeatureSpec, config: ModelConfig,
            heads: list[HeadSpec] | None = None) -> PreparedData:
    """Extract arrays from a wide frame under the contract above."""
    df = df.reset_index(drop=True)
    n = len(df)
    issues: list[str] = []

    numeric = np.full((n, len(spec.numeric_vars)), np.nan)
    numeric_status = np.full((n, len(spec.numeric_vars)), STATUS_STRUCTURAL,
                             dtype=np.int64)
    for j, var in enumerate(spec.numeric_vars):
        if var not in df.columns:
            continue  # absent column = structural for all rows
        values = pd.to_numeric(df[var], errors="coerce").to_numpy(dtype=float).copy()
        status = _status_column(df, var, ~np.isnan(values), issues)
        forced = (status != STATUS_OBSERVED) & ~np.isnan(values)
        if forced.any():
            issues.append(
                f"{var}: {int(forced.sum())} values with status != 0 forced "
                "to missing (never treated as measured)")
        values[status != STATUS_OBSERVED] = np.nan
        numeric[:, j] = values
        numeric_status[:, j] = status

    cat_code = np.full((n, len(spec.cat_vars)), -1, dtype=np.int64)
    cat_status = np.full((n, len(spec.cat_vars)), STATUS_STRUCTURAL,
                         dtype=np.int64)
    for j, var in enumerate(spec.cat_vars):
        if var not in df.columns:
            continue
        raw = df[var].astype("string").to_numpy(dtype=object)
        present = np.array([v is not pd.NA and v is not None and str(v) != "<NA>"
                            and str(v) != "nan" for v in raw])
        status = _status_column(df, var, present, issues)
        vocab = spec.cat_vocab[var]
        index = {v: i for i, v in enumerate(vocab)}
        codes = np.array([index.get(str(v), len(vocab)) if p else -1
                          for v, p in zip(raw, present)], dtype=np.int64)
        codes[status != STATUS_OBSERVED] = -1
        cat_code[:, j] = codes
        cat_status[:, j] = status

    # Age / row policy (assumption A3: adults primary, younger flagged).
    if "age_years" in df.columns:
        age = pd.to_numeric(df["age_years"], errors="coerce").to_numpy(dtype=float).copy()
        if "age_years__status" in df.columns:
            st = _status_column(df, "age_years", ~np.isnan(age), issues)
            age[st != STATUS_OBSERVED] = np.nan
    else:
        age = np.full(n, np.nan)
    is_aggregate = np.zeros(n, dtype=bool)
    if "record_kind" in df.columns:
        is_aggregate = (df["record_kind"].astype("string") == "aggregate_cell"
                        ).fillna(False).to_numpy(dtype=bool)
    row_trainable = ~is_aggregate
    if config.adults_only:
        row_trainable &= ~(age < config.minor_age_years)  # unknown age kept

    # Labels: partial-label masks from status + tier policy (schema sec. 7).
    heads = heads if heads is not None else config.head_specs()
    labels: dict[str, np.ndarray] = {}
    label_mask: dict[str, np.ndarray] = {}
    label_weight: dict[str, np.ndarray] = {}
    survey_w = np.ones(n)
    if config.use_survey_weight and "survey_weight" in df.columns:
        survey_w = pd.to_numeric(df["survey_weight"], errors="coerce"
                                 ).fillna(1.0).to_numpy(dtype=float).copy()
    for head in heads:
        y = np.full(n, np.nan)
        status = np.full(n, STATUS_STRUCTURAL, dtype=np.int64)
        if head.label_var in df.columns:
            y = pd.to_numeric(df[head.label_var], errors="coerce"
                              ).to_numpy(dtype=float).copy()
            status = _status_column(df, head.label_var, ~np.isnan(y), issues)
            y[status != STATUS_OBSERVED] = np.nan
        tier = np.full(n, np.nan)
        if head.tier_var in df.columns:
            tier = pd.to_numeric(df[head.tier_var], errors="coerce"
                                 ).to_numpy(dtype=float).copy()
        tier = np.maximum(tier, head.min_tier)  # NaN propagates, handled below
        weights = np.array([
            config.tier_weights.get(int(t), config.missing_tier_weight)
            if np.isfinite(t) else config.missing_tier_weight for t in tier])
        mask = (status == STATUS_OBSERVED) & np.isfinite(y) & (weights > 0) \
            & row_trainable
        labels[head.name] = y
        label_mask[head.name] = mask
        label_weight[head.name] = weights * survey_w

    # Calibration key: grouping only, never a feature.
    if "calibration_group_key" in df.columns:
        key = df["calibration_group_key"].astype("string").fillna("unknown")
        calibration_key = key.to_numpy(dtype=object)
    elif "dataset_id" in df.columns:
        ds = df["dataset_id"].astype("string").fillna("unknown")
        cycle = (df["dataset_cycle_wave"].astype("string").fillna("")
                 if "dataset_cycle_wave" in df.columns
                 else pd.Series([""] * n))
        calibration_key = (ds + "|" + cycle).to_numpy(dtype=object)
    else:
        calibration_key = np.array(["unknown"] * n, dtype=object)

    record_id = (df["record_id"].astype("string").to_numpy(dtype=object)
                 if "record_id" in df.columns else None)

    return PreparedData(
        spec=spec, numeric=numeric, numeric_status=numeric_status,
        cat_code=cat_code, cat_status=cat_status, labels=labels,
        label_mask=label_mask, label_weight=label_weight,
        calibration_key=calibration_key, row_trainable=row_trainable,
        age_years=age, record_id=record_id, issues=issues)


def learn_country_vocab(df: pd.DataFrame) -> list[str]:
    if "country_of_measurement" not in df.columns:
        return []
    values = df["country_of_measurement"].astype("string").dropna().unique()
    return sorted(str(v) for v in values)


def transform_y(head: HeadSpec, y: np.ndarray) -> np.ndarray:
    if head.transform == "log1p":
        return np.log1p(np.maximum(y, 0.0))
    return y.astype(float)


def inverse_y(head: HeadSpec, z: np.ndarray) -> np.ndarray:
    if head.transform == "log1p":
        return np.expm1(z)
    return z.astype(float)


def validate_frame(df: pd.DataFrame) -> list[str]:
    """Contract checks for a T11 frame; returns human-readable issues."""
    issues: list[str] = []
    if len(df) == 0:
        issues.append("frame is empty")
    status_cols = [c for c in df.columns if c.endswith("__status")]
    for col in status_cols:
        var = col[: -len("__status")]
        if var not in df.columns:
            issues.append(f"{col} present but value column {var} absent")
            continue
        status = pd.to_numeric(df[col], errors="coerce")
        bad = status.notna() & ~status.isin(list(VALID_STATUS))
        if bad.any():
            issues.append(f"{col}: {int(bad.sum())} invalid status codes")
        values = pd.to_numeric(df[var], errors="coerce") \
            if df[var].dtype.kind in "biufc" else df[var]
        present = values.notna()
        leak = present & (status != STATUS_OBSERVED)
        if leak.any():
            issues.append(
                f"{var}: {int(leak.sum())} non-null values with status != 0 "
                "(value must be null unless observed)")
        missing_value = ~present & (status == STATUS_OBSERVED)
        if missing_value.any():
            issues.append(
                f"{var}: {int(missing_value.sum())} rows status 0 but null value")
    return issues
