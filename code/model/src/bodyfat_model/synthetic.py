"""Synthetic pooled data conforming to the T11 contract.

Purpose: exercise training/inference end-to-end before T11 lands, with the
missingness semantics intact (structural panels per simulated dataset,
measured-missing, not-applicable bust for men, eligibility exclusions,
qc-rejected, source-imputed labels at status 9 with null values, partial
labels, label tiers, calibration offsets per dataset). The generative
process is a rough physiological sketch, not an epidemiological claim; no
number here should be quoted as a population fact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .contract import (CATEGORICAL_GROUPS, NUMERIC_GROUPS, STATUS_ELIGIBILITY,
                       STATUS_MEASURED_MISSING, STATUS_NOT_APPLICABLE,
                       STATUS_OBSERVED, STATUS_QC_REJECTED,
                       STATUS_SOURCE_IMPUTED, STATUS_STRUCTURAL,
                       STATUS_UNKNOWN)

_DATASETS = ["nhanes", "knhanes", "statlib", "ansur2", "bodym", "own_protocol"]
_DATASET_P = [0.35, 0.15, 0.08, 0.15, 0.12, 0.15]
_COUNTRY = {"nhanes": "US", "knhanes": "KR", "statlib": "US", "ansur2": "US",
            "bodym": "US", "own_protocol": "JP"}
# Label calibration offsets per dataset (body-fat percentage points / VAT
# multiplier): the effect calibration intercepts exist to absorb.
_BF_OFFSET = {"nhanes": 0.3, "knhanes": -0.2, "statlib": 1.0, "ansur2": 0.0,
              "bodym": 0.0, "own_protocol": 0.0}
_VAT_MULT = {"nhanes": 1.10, "knhanes": 1.0, "statlib": 1.0, "ansur2": 1.0,
             "bodym": 1.0, "own_protocol": 0.95}

_LABEL_VARS = [
    "label_bodyfat_pct_incl_breast", "label_bodyfat_pct_excl_breast",
    "label_fat_mass_kg", "label_lean_soft_tissue_kg",
    "label_fat_free_mass_kg", "label_bone_mineral_content_kg",
    "label_appendicular_lean_kg", "label_trunk_fat_mass_kg",
    "label_trunk_fat_pct_of_trunk", "label_trunk_fat_pct_of_total_fat",
    "label_trunk_lean_kg", "label_vat_area_cm2", "label_sat_area_cm2",
    "label_vat_volume_cm3", "label_sat_volume_cm3",
]


def _ancestry(rng, country: np.ndarray) -> np.ndarray:
    u = rng.random(len(country))
    us_labels = np.select(
        [u < 0.55, u < 0.70, u < 0.88, u < 0.94],
        ["european_ancestry", "african_ancestry", "hispanic_latino_any",
         "east_asian"], default="mixed_or_other")
    return np.where(country == "US", us_labels,
                    np.where(u < 0.97, "east_asian", "mixed_or_other"))


def generate_synthetic(n: int = 4000, seed: int = 20261216) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dataset = rng.choice(_DATASETS, size=n, p=_DATASET_P)
    female = rng.random(n) < 0.5
    female[dataset == "statlib"] = False  # StatLib cohort is men
    age = np.clip(rng.normal(45, 16, n), 18, 85)
    minor = (rng.random(n) < 0.06) & np.isin(dataset, ["nhanes", "bodym"])
    age[minor] = rng.uniform(12, 17.9, minor.sum())
    age[dataset == "ansur2"] = rng.uniform(18, 45, (dataset == "ansur2").sum())
    country = np.array([_COUNTRY[d] for d in dataset])

    height = np.where(female, rng.normal(160, 6, n), rng.normal(172, 7, n))
    height += np.where(country == "US", 4, 0) - np.where(minor, 8, 0)
    lean = np.where(female, rng.normal(40, 5, n), rng.normal(55, 7, n)) \
        * (height / 165) ** 1.5
    bf_logit = (-0.9 + 0.9 * female + 0.012 * (age - 40)
                + np.where(country == "US", 0.25, 0.0)
                + rng.normal(0, 0.45, n))
    bf_pct_true = 100 / (1 + np.exp(-bf_logit)) * 0.75 + 4
    fat_mass_true = lean * bf_pct_true / np.maximum(100 - bf_pct_true, 5) * 0.92
    bmc = np.where(female, 2.2, 3.0) + rng.normal(0, 0.3, n)
    weight = lean + fat_mass_true + bmc
    bf_pct_true = 100 * fat_mass_true / weight

    waist = 52 + 1.15 * fat_mass_true + 0.18 * lean + 6 * (~female) \
        + rng.normal(0, 3.5, n)
    hip = 78 + 0.85 * fat_mass_true + 0.25 * lean + 4 * female \
        + rng.normal(0, 3, n)
    chest = 72 + 0.55 * fat_mass_true + 0.35 * lean + rng.normal(0, 3, n)
    upper_arm = 20 + 0.28 * fat_mass_true + 0.12 * lean + rng.normal(0, 1.5, n)
    thigh = 42 + 0.45 * fat_mass_true + 0.18 * lean + rng.normal(0, 2, n)
    calf = 30 + 0.18 * fat_mass_true + 0.10 * lean + rng.normal(0, 1.5, n)
    neck = 30 + 0.12 * fat_mass_true + 4 * (~female) + rng.normal(0, 1.2, n)
    forearm = 22 + 0.10 * fat_mass_true + 0.08 * lean + rng.normal(0, 1, n)
    wrist = 15 + 0.03 * fat_mass_true + 1.2 * (~female) + rng.normal(0, 0.6, n)
    ankle = 21 + 0.06 * fat_mass_true + rng.normal(0, 0.8, n)
    knee = 34 + 0.15 * fat_mass_true + rng.normal(0, 1.5, n)
    shoulder = chest + 12 + rng.normal(0, 3, n)
    abdomen = waist + 2 + rng.normal(0, 2, n)
    head = rng.normal(56, 1.8, n)
    sitting = height * 0.52 + rng.normal(0, 2, n)

    skin = lambda base, k: np.clip(base + k * fat_mass_true
                                   + rng.normal(0, 2.5, n), 2, 60)  # noqa: E731
    us_fat_abd = np.clip(4 + 0.55 * fat_mass_true + rng.normal(0, 3, n), 1, 60)

    # Breast (women): mass grows with fat mass; bra form quantises intervals.
    breast_mass = np.where(
        female, np.exp(rng.normal(np.log(0.55), 0.45, n))
        * (0.6 + fat_mass_true / 25), 0.0)
    breast_fat_frac = np.clip(rng.normal(0.7, 0.12, n), 0.3, 0.95)
    underbust = chest - 4 + rng.normal(0, 1.5, n)
    bust_diff = np.clip(4 + 14 * breast_mass + rng.normal(0, 1.2, n), 2, 32)
    bust_top = underbust + bust_diff

    vat_true = np.exp(2.6 + 0.035 * (waist - 80) + 0.012 * (age - 40)
                      + 0.35 * (~female) + rng.normal(0, 0.45, n))
    sat_true = np.exp(3.4 + 0.045 * (waist - 80) + 0.25 * female
                      + rng.normal(0, 0.4, n))
    trunk_fat = fat_mass_true * np.clip(rng.normal(0.52, 0.06, n), 0.3, 0.75)
    trunk_lean = lean * 0.48

    values: dict[str, np.ndarray] = {
        "age_years": age, "height_cm": height, "weight_kg": weight,
        "sitting_height_cm": sitting, "neck_circ_cm": neck,
        "shoulder_circ_cm": shoulder, "chest_circ_cm": chest,
        "bust_top_circ_cm": bust_top, "underbust_circ_cm": underbust,
        "waist_circ_cm": waist, "abdomen_circ_cm": abdomen,
        "hip_buttock_circ_cm": hip, "upper_arm_circ_cm": upper_arm,
        "forearm_circ_cm": forearm, "wrist_circ_cm": wrist,
        "thigh_circ_cm": thigh, "knee_circ_cm": knee, "calf_circ_cm": calf,
        "ankle_circ_cm": ankle, "head_circ_cm": head,
        "upper_arm_length_cm": height * 0.19 + rng.normal(0, 1.5, n),
        "arm_length_cm": height * 0.44 + rng.normal(0, 2, n),
        "forearm_length_cm": height * 0.16 + rng.normal(0, 1.2, n),
        "leg_length_cm": height * 0.49 + rng.normal(0, 2, n),
        "thigh_length_cm": height * 0.245 + rng.normal(0, 1.5, n),
        "shank_length_cm": height * 0.246 + rng.normal(0, 1.5, n),
        "trunk_length_cm": height * 0.30 + rng.normal(0, 2, n),
        "shoulder_breadth_cm": 36 + 0.08 * lean + rng.normal(0, 2, n),
        "hip_breadth_cm": 28 + 0.15 * fat_mass_true + rng.normal(0, 1.5, n),
        "abdominal_depth_cm": 16 + 0.35 * fat_mass_true + rng.normal(0, 1.5, n),
        "chest_depth_cm": 19 + 0.15 * fat_mass_true + rng.normal(0, 1.2, n),
        "skinfold_triceps_mm": skin(6, 0.55),
        "skinfold_biceps_mm": skin(4, 0.35),
        "skinfold_subscapular_mm": skin(7, 0.6),
        "skinfold_suprailiac_mm": skin(6, 0.65),
        "skinfold_abdominal_mm": skin(7, 0.8),
        "skinfold_thigh_mm": skin(8, 0.6),
        "skinfold_calf_mm": skin(5, 0.35),
        "skinfold_chest_pectoral_mm": skin(5, 0.4),
        "skinfold_midaxillary_mm": skin(6, 0.55),
        "us_subcut_fat_abdomen_mm": us_fat_abd,
        "us_subcut_fat_upper_arm_mm": np.clip(us_fat_abd * 0.55
                                              + rng.normal(0, 2, n), 1, 50),
        "us_subcut_fat_thigh_mm": np.clip(us_fat_abd * 0.7
                                          + rng.normal(0, 2, n), 1, 50),
        "us_subcut_fat_calf_mm": np.clip(us_fat_abd * 0.35
                                         + rng.normal(0, 1.5, n), 1, 40),
        "us_muscle_abdomen_mm": rng.normal(12, 2, n),
        "us_muscle_upper_arm_mm": 22 + 0.15 * lean + rng.normal(0, 2, n),
        "us_muscle_thigh_mm": 42 + 0.25 * lean + rng.normal(0, 3, n),
        "us_muscle_calf_mm": 34 + 0.2 * lean + rng.normal(0, 3, n),
        "bra_band_nominal_cm": np.round(underbust / 5) * 5,
        "bust_diff_cm": bust_diff,
        "breast_volume_est_ml": breast_mass * 1000 / 0.98
        * np.exp(rng.normal(0, 0.18, n)),
        "breast_mass_est_kg": breast_mass * np.exp(rng.normal(0, 0.18, n)),
        "breast_fat_mass_est_kg": breast_mass * breast_fat_frac
        * np.exp(rng.normal(0, 0.22, n)),
        "bia_resistance_ohm": np.clip(650 - 4 * lean + 2 * fat_mass_true
                                      + rng.normal(0, 30, n), 200, 900),
        "bia_reactance_ohm": np.clip(55 + rng.normal(0, 8, n), 15, 120),
        "bia_frequency_khz": np.full(n, 50.0),
        "bia_device_bodyfat_pct": np.clip(bf_pct_true + rng.normal(0, 3.5, n),
                                          3, 65),
    }
    values["bra_under_lo_cm"] = values["bra_band_nominal_cm"] - 2.5
    values["bra_under_hi_cm"] = values["bra_band_nominal_cm"] + 2.5
    cup_centre = np.round((bust_diff - 10) / 2.5) * 2.5 + 10
    values["bra_cup_diff_lo_cm"] = cup_centre - 1.25
    values["bra_cup_diff_hi_cm"] = cup_centre + 1.25

    bf_offset = np.array([_BF_OFFSET[d] for d in dataset])
    vat_mult = np.array([_VAT_MULT[d] for d in dataset])
    bf_label = bf_pct_true + bf_offset + rng.normal(0, 0.8, n)
    fat_label = weight * bf_label / 100
    excl_label = np.where(
        female,
        100 * (fat_mass_true - breast_mass * breast_fat_frac)
        / np.maximum(weight - breast_mass, 1) + rng.normal(0, 0.7, n),
        bf_label)  # men unchanged (assumption A2)
    labels: dict[str, np.ndarray] = {
        "label_bodyfat_pct_incl_breast": bf_label,
        "label_bodyfat_pct_excl_breast": excl_label,
        "label_fat_mass_kg": fat_label,
        "label_lean_soft_tissue_kg": lean + rng.normal(0, 0.6, n),
        "label_fat_free_mass_kg": lean + bmc + rng.normal(0, 0.6, n),
        "label_bone_mineral_content_kg": bmc,
        "label_appendicular_lean_kg": lean * 0.42 + rng.normal(0, 0.5, n),
        "label_trunk_fat_mass_kg": trunk_fat,
        "label_trunk_fat_pct_of_trunk": 100 * trunk_fat
        / (trunk_fat + trunk_lean),
        "label_trunk_fat_pct_of_total_fat": 100 * trunk_fat / fat_mass_true,
        "label_trunk_lean_kg": trunk_lean,
        "label_vat_area_cm2": vat_true * vat_mult * np.exp(rng.normal(0, 0.12, n)),
        "label_sat_area_cm2": sat_true * np.exp(rng.normal(0, 0.1, n)),
        "label_vat_volume_cm3": vat_true * 38 * np.exp(rng.normal(0, 0.15, n)),
        "label_sat_volume_cm3": sat_true * 55 * np.exp(rng.normal(0, 0.15, n)),
    }

    # ---- protocol panels: which variable groups each dataset measures ----
    measured_groups = {
        "nhanes": {"population", "core", "circumference", "skinfold",
                   "length_breadth_depth"},
        "knhanes": {"population", "core", "circumference"},
        "statlib": {"population", "core", "circumference"},
        "ansur2": {"population", "core", "circumference",
                   "length_breadth_depth"},
        "bodym": {"population", "core", "circumference",
                  "length_breadth_depth"},
        "own_protocol": {"population", "core", "circumference",
                         "length_breadth_depth", "skinfold", "ultrasound",
                         "breast", "bia"},
    }
    # Within-group restrictions per dataset (structural for the rest).
    circ_keep = {
        "nhanes": {"waist_circ_cm", "hip_buttock_circ_cm", "upper_arm_circ_cm",
                   "thigh_circ_cm", "calf_circ_cm"},
        "knhanes": {"waist_circ_cm"},
        "statlib": {"neck_circ_cm", "chest_circ_cm", "abdomen_circ_cm",
                    "hip_buttock_circ_cm", "thigh_circ_cm", "knee_circ_cm",
                    "ankle_circ_cm", "upper_arm_circ_cm", "forearm_circ_cm",
                    "wrist_circ_cm"},
    }
    skin_keep = {"nhanes": {"skinfold_triceps_mm", "skinfold_subscapular_mm"}}
    length_keep = {
        "nhanes": {"upper_arm_length_cm", "thigh_length_cm"},
        "bodym": {"arm_length_cm", "leg_length_cm", "shoulder_breadth_cm",
                  "trunk_length_cm"},
    }

    status: dict[str, np.ndarray] = {}
    for group, variables in NUMERIC_GROUPS.items():
        if group in ("derived_shell", "derived_index"):
            continue  # computed below from observed inputs only
        for var in variables:
            st = np.full(n, STATUS_STRUCTURAL, dtype=np.int64)
            for ds in _DATASETS:
                rows = dataset == ds
                if group not in measured_groups[ds]:
                    continue
                keep = True
                if group == "circumference" and ds in circ_keep:
                    keep = var in circ_keep[ds]
                if group == "skinfold" and ds in skin_keep:
                    keep = var in skin_keep[ds]
                if group == "length_breadth_depth" and ds in length_keep:
                    keep = var in length_keep[ds]
                if var == "sitting_height_cm" and ds not in ("ansur2", "own_protocol"):
                    keep = False
                if keep:
                    st[rows] = STATUS_OBSERVED
            # Not-applicable: bust/bra variables for men.
            if var in ("bust_top_circ_cm", "underbust_circ_cm") or group == "breast":
                st[~female] = STATUS_NOT_APPLICABLE
            # Measured-missing and qc-rejected among observed.
            obs = st == STATUS_OBSERVED
            st[obs & (rng.random(n) < 0.03)] = STATUS_MEASURED_MISSING
            obs = st == STATUS_OBSERVED
            st[obs & (rng.random(n) < 0.005)] = STATUS_QC_REJECTED
            status[var] = st

    # Derived features: computed only from status-0 inputs (schema sec. 10.5).
    def obs(var):
        return np.where(status[var] == STATUS_OBSERVED, values[var], np.nan)

    def shell(circ_var, skin_var):
        c, s = obs(circ_var), obs(skin_var) / 10.0
        core = c - np.pi * s
        area = c * s / 2 - np.pi * s ** 2 / 4
        frac = area / (c ** 2 / (4 * np.pi))
        return core, area, frac

    derived: dict[str, np.ndarray] = {}
    for site, circ_var, skin_var in [
            ("upper_arm", "upper_arm_circ_cm", "skinfold_triceps_mm"),
            ("waist", "waist_circ_cm", "skinfold_abdominal_mm"),
            ("thigh", "thigh_circ_cm", "skinfold_thigh_mm"),
            ("calf", "calf_circ_cm", "skinfold_calf_mm"),
            ("forearm", "forearm_circ_cm", "skinfold_biceps_mm")]:
        core, area, frac = shell(circ_var, skin_var)
        derived[f"shell_core_circ_{site}_cm"] = core
        derived[f"shell_area_{site}_cm2"] = area
        derived[f"shell_fraction_{site}"] = frac
    derived["bmi_kg_m2"] = obs("weight_kg") / (obs("height_cm") / 100) ** 2
    derived["waist_height_ratio"] = obs("waist_circ_cm") / obs("height_cm")
    derived["waist_hip_ratio"] = obs("waist_circ_cm") / obs("hip_buttock_circ_cm")
    derived["relative_fat_mass_pct"] = (
        64 - 20 * obs("height_cm") / obs("waist_circ_cm") + 12 * female)
    skin_cols = [v for v in NUMERIC_GROUPS["skinfold"]]
    skin_obs = np.vstack([obs(v) for v in skin_cols])
    derived["skinfold_sum_mm"] = np.where(
        np.all(~np.isnan(skin_obs), axis=0), np.nansum(skin_obs, axis=0), np.nan)
    for var, arr in derived.items():
        values[var] = arr
        status[var] = np.where(np.isnan(arr), 7, STATUS_OBSERVED).astype(np.int64)
    # Remaining derived variables exist in schema but are not materialised
    # by this generator: structural.
    for group in ("derived_shell", "derived_index"):
        for var in NUMERIC_GROUPS[group]:
            if var not in values:
                values[var] = np.full(n, np.nan)
                status[var] = np.full(n, STATUS_STRUCTURAL, dtype=np.int64)

    # ---- labels: availability, tiers, eligibility, imputed ----------------
    label_status: dict[str, np.ndarray] = {}
    tier_bodyfat = np.full(n, np.nan)
    tier_vat = np.full(n, np.nan)
    dxa = np.isin(dataset, ["nhanes", "knhanes", "own_protocol"])
    own_dxa = (dataset == "own_protocol") & (rng.random(n) < 0.6)
    has_bodyfat = dxa.copy()
    has_bodyfat[dataset == "own_protocol"] = own_dxa[dataset == "own_protocol"]
    has_bodyfat |= dataset == "statlib"
    has_vat = (dataset == "nhanes") | own_dxa
    eligible = ~((dataset == "nhanes") & (age > 59))  # DXA age limit sketch
    for var in _LABEL_VARS:
        st = np.full(n, STATUS_STRUCTURAL, dtype=np.int64)
        if var in ("label_vat_area_cm2", "label_sat_area_cm2",
                   "label_vat_volume_cm3", "label_sat_volume_cm3"):
            st[has_vat] = STATUS_OBSERVED
        elif var == "label_bodyfat_pct_excl_breast":
            # Constructed label: women need a breast estimate (own protocol,
            # or NHANES with an external estimate sketch); men equal incl.
            st[has_bodyfat & (~female)] = STATUS_OBSERVED
            st[own_dxa & female] = STATUS_OBSERVED
            st[(dataset == "nhanes") & female & eligible] = STATUS_OBSERVED
        elif var in ("label_trunk_fat_mass_kg", "label_trunk_fat_pct_of_trunk",
                     "label_trunk_fat_pct_of_total_fat", "label_trunk_lean_kg",
                     "label_appendicular_lean_kg"):
            st[has_bodyfat & (dataset != "statlib")] = STATUS_OBSERVED
        elif var == "label_bodyfat_pct_incl_breast":
            st[has_bodyfat] = STATUS_OBSERVED
        else:  # masses from DXA datasets
            st[has_bodyfat & (dataset != "statlib")] = STATUS_OBSERVED
        st[(st == STATUS_OBSERVED) & ~eligible] = STATUS_ELIGIBILITY
        obs_mask = st == STATUS_OBSERVED
        st[obs_mask & (rng.random(n) < 0.05)] = STATUS_SOURCE_IMPUTED
        obs_mask = st == STATUS_OBSERVED
        st[obs_mask & (rng.random(n) < 0.02)] = STATUS_MEASURED_MISSING
        label_status[var] = st
    tier_bodyfat[has_bodyfat & (dataset != "statlib")] = 2
    tier_bodyfat[dataset == "statlib"] = 3
    tier_vat[has_vat] = 3  # DXA-estimated VAT (schema section 6)

    # ---- assemble frame ----------------------------------------------------
    frame: dict[str, object] = {
        "record_id": [f"syn-{i:06d}" for i in range(n)],
        "dataset_id": dataset,
        "dataset_cycle_wave": np.where(dataset == "nhanes", "2015-2016", "synthetic"),
        "record_kind": "individual",
        "calibration_group_key": [f"{d}|synthetic" for d in dataset],
        "survey_weight": np.exp(rng.normal(0, 0.3, n)),
        "sex_recorded": np.where(female, "female", "male"),
        "country_of_measurement": country,
        "ancestry_ethnicity_harmonised": _ancestry(rng, country),
        "athlete_status": np.where(dataset == "ansur2", "military",
                                   "general_population"),
        "menopausal_status": np.where(
            female, np.where(age > 52, "post", "pre"), "not_applicable"),
        "pregnancy_status": np.where(female, "not_pregnant", "not_applicable"),
        "label_tier_bodyfat": tier_bodyfat,
        "label_tier_vat": tier_vat,
        "label_method_bodyfat": np.where(
            dataset == "statlib", "hydrostatic_siri", "dxa"),
        "label_method_vat": "dxa_estimated",
        "vat_measurement_level": "l4_l5",
    }
    waist_site = {"nhanes": "iliac_crest", "knhanes": "midpoint_rib_iliac",
                  "statlib": "umbilical_omphalion",
                  "ansur2": "umbilical_omphalion",
                  "bodym": "scan_derived_level_unknown",
                  "own_protocol": "midpoint_rib_iliac"}
    frame["waist_site_code"] = [waist_site[d] for d in dataset]
    frame["circumference_method"] = np.where(
        dataset == "bodym", "scan_derived_3d", "tape_measured")
    frame["height_method"] = "stadiometer"
    frame["weight_method"] = "scale_measured"
    frame["upper_arm_site_code"] = np.where(
        np.isin(dataset, ["ansur2", "statlib"]), "flexed_max",
        "midpoint_relaxed")
    frame["breast_representation"] = np.where(
        ~female, "not_applicable",
        np.where(dataset == "own_protocol", "both", "none"))
    frame["bra_system"] = np.where(dataset == "own_protocol", "JP", "unknown")
    cup_letters = ["AA", "A", "B", "C", "D", "E", "F", "G", "H"]
    cup_idx = np.clip(np.round((bust_diff - 7.5) / 2.5).astype(int), 0, 8)
    frame["bra_cup_label"] = [cup_letters[i] if f else None
                              for i, f in zip(cup_idx, female)]
    for group_vars in CATEGORICAL_GROUPS.values():
        for var in group_vars:
            if var not in frame:
                frame[var] = "unknown"

    for var, arr in values.items():
        st = status[var]
        frame[var] = np.where(st == STATUS_OBSERVED, arr, np.nan)
        frame[f"{var}__status"] = st
    for var in _LABEL_VARS:
        st = label_status[var]
        frame[var] = np.where(st == STATUS_OBSERVED, labels[var], np.nan)
        frame[f"{var}__status"] = st
    # Population categoricals are always observed in this generator.
    for var in ("sex_recorded", "country_of_measurement",
                "ancestry_ethnicity_harmonised", "athlete_status",
                "menopausal_status"):
        frame[f"{var}__status"] = np.full(n, STATUS_OBSERVED, dtype=np.int64)
    frame["age_years"] = age
    frame["age_years__status"] = np.full(n, STATUS_OBSERVED, dtype=np.int64)
    return pd.DataFrame(frame)
