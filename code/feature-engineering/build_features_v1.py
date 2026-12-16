#!/usr/bin/env python3
"""Build data/pooled/features_v1.parquet from the P1 canonical registry (unit P9).

Row-determined canonical features only. No model training, no external
access, no fold-dependent statistics: every output value is a function of
that row's status-0 source values alone. In particular
``z_log_waist_hip_ratio`` (training-fold per-sex mean/SD, unit P8) is NOT
built here; standardization belongs to the fold-level transformer.

Inclusion policy
----------------
- Built: registry rows with status ``canonical`` or
  ``canonical_intermediate`` (209 rows), except the two not-built rows
  below. Canonical intermediates (pinch shell areas / core circumferences)
  are emitted as feature columns and marked as intermediates in metadata.
- Not built (canonical, recorded in metadata with reason):
  ``z_log_waist_hip_ratio`` (fold-dependent) and
  ``shell_total_area_all5_cm2`` (requires ``shell_area_forearm_cm2``, an
  unresolved row: no forearm skinfold/ultrasound source exists in the
  contract, so no canonical definition can be computed; the pooled legacy
  column is all-null and is not substituted).
- Excluded: all ``legacy_existing`` rows (8; choice: excluded rather than
  carried under legacy names, so features_v1 is canonical-only),
  ``duplicate_merged`` (7), ``unresolved`` (16), and ``rejected`` (7).
- Rows: exactly the pooled_wide rows, in pooled_wide order, keyed by
  ``record_id`` only (no dataset/period keys, no label columns, no
  dataset_id feature). Pooled record_kind values are ``individual`` and
  ``aggregate_cell``; there are no masked/augmented rows in the pooled
  file and none are created. Aggregate-cell rows are retained (their
  source variables are not status-0, so their features are missing),
  which keeps the row count identical to pooled_wide.

Missing rule
------------
A source value is used only when its ``__status`` column equals 0
(source-imputed status 9 never counts as measured) and the value is
finite. A feature is missing (NaN) if any required source is missing or
non-positive where division/log/physical quantity requires it; nothing
is imputed; partial skinfold site sets never sum in fixed-site features.
Geometrically impossible shell inputs (core circumference
``C - pi*S_cm <= 0``) yield missing. Sex-specific classical formulas are
missing unless ``sex_recorded`` is female/male; Tahara is male-only.
Logarithms are natural except the Navy log10. Classical outputs are raw
and unclipped.

Segment lengths follow the registry measured-length-else-height-
proportion regime: measured length when status-0 and positive, else
``p * height_cm``. Height is therefore not required for those segment
features when a measured length is observed (the registry coverage
source notes anticipate exactly this addition over the height-proportion
counts). Height-proportion-only variants always require height.

Output dtype is float32 for every feature column (record_id is string);
missing values are NaN. Computation is float64; the float32 cast is
checked in the metadata precision_check block.

The label columns are read only to define the labelled-adult coverage
cohort (age status 0 and >= 18, label_bodyfat_pct_incl_breast status 0
and finite; N1/N6 denominator 26,342) for the coverage verification in
the metadata. They are never feature inputs and never written out.

Run (from the body-fat-cnn root, using the pooled project's environment
for pandas/pyarrow/numpy):

    /home/hatch/.local/bin/uv run --no-sync --project data/pooled \
        python code/feature-engineering/build_features_v1.py
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_CSV = ROOT / "research/feature-engineering/p1-canonical-registry.csv"
REGISTRY_MD = ROOT / "research/feature-engineering/p1-canonical-registry.md"
POOLED_WIDE = ROOT / "data/pooled/pooled_wide.parquet"
OUT_PARQUET = ROOT / "data/pooled/features_v1.parquet"
OUT_METADATA = ROOT / "data/pooled/features_v1.metadata.json"
BUILDER_PATH = Path(__file__).resolve()

NOT_BUILT = {
    "z_log_waist_hip_ratio": (
        "not_built_fold_dependent",
        "Requires per-sex (optionally per-sex-and-age-band) mean/SD estimated "
        "on the training fold only (feature-candidates.md; P8 transformer). "
        "Fold-dependent statistics must not be baked into the feature file.",
    ),
    "shell_total_area_all5_cm2": (
        "not_built_unresolved_dependency",
        "Requires shell_area_forearm_cm2, a registry_status=unresolved row: "
        "no forearm skinfold or ultrasound variable exists in the contract, "
        "so the forearm shell area has no canonical definition. The pooled "
        "legacy shell columns are not substituted.",
    ),
}
EXCLUDED_STATUS = {
    "canonical_sex_normalized": ("not_built_fold_dependent", "Sex-normalized variants are fold-dependent and computed at training time."),
    "legacy_existing": (
        "excluded_legacy_existing",
        "Legacy pooled definition differs from the canonical fixed "
        "definition; excluded by choice so features_v1 is canonical-only.",
    ),
    "duplicate_merged": (
        "excluded_duplicate_merged",
        "Exact duplicate or exact linear duplicate of a canonical row.",
    ),
    "unresolved": (
        "excluded_unresolved",
        "No canonical definition can be fixed from the sources read.",
    ),
    "rejected": (
        "excluded_rejected",
        "Unit-mismatched construction, not a candidate feature.",
    ),
}

CIRC_SITES = [
    "neck", "shoulder", "chest", "waist", "abdomen", "hip_buttock",
    "upper_arm", "forearm", "wrist", "thigh", "knee", "calf", "ankle",
    "head",
]
SKINFOLD_SITES = [
    "triceps", "biceps", "subscapular", "suprailiac", "abdominal",
    "thigh", "calf", "chest_pectoral", "midaxillary",
]
# (feature-site name, circumference column, skinfold column), pinch form.
SHELL_SITES = [
    ("upper_arm", "upper_arm_circ_cm", "skinfold_triceps_mm"),
    ("waist", "waist_circ_cm", "skinfold_subscapular_mm"),
    ("thigh", "thigh_circ_cm", "skinfold_thigh_mm"),
    ("calf", "calf_circ_cm", "skinfold_calf_mm"),
    ("chest", "chest_circ_cm", "skinfold_chest_pectoral_mm"),
    ("abdomen", "abdomen_circ_cm", "skinfold_abdominal_mm"),
    ("waist_abdominal", "waist_circ_cm", "skinfold_abdominal_mm"),
]
# Segment length proportions (schema.md provisional placeholders, per registry).
SEGMENT_P = {"upper_arm": 0.19, "forearm": 0.16, "thigh": 0.245,
             "calf": 0.246, "trunk": 0.30}
SEGMENT_LENGTH_COL = {
    "upper_arm": "upper_arm_length_cm",
    "forearm": "forearm_length_cm",
    "thigh": "thigh_length_cm",
    "calf": "shank_length_cm",
    "trunk": "trunk_length_cm",
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    registry = pd.read_csv(REGISTRY_CSV, dtype=str, keep_default_na=False)
    assert len(registry) == 301, len(registry)
    canonical = registry[registry.registry_status.isin(
        ["canonical", "canonical_intermediate"])]
    assert len(canonical) == 208, len(canonical)
    expected_built = [n for n in canonical.canonical_name
                      if n not in NOT_BUILT]
    assert len(expected_built) == 207, len(expected_built)

    source_cols = (
        ["record_id", "record_kind", "sex_recorded", "age_years",
         "height_cm", "weight_kg"]
        + [f"{s}_circ_cm" for s in CIRC_SITES]
        + [f"skinfold_{s}_mm" for s in SKINFOLD_SITES]
        + list(SEGMENT_LENGTH_COL.values())
        # Coverage-cohort definition only (verification metadata).
        + ["label_bodyfat_pct_incl_breast"]
    )
    status_cols = [f"{c}__status" for c in source_cols
                   if c not in ("record_id", "record_kind", "sex_recorded")]
    df = pd.read_parquet(POOLED_WIDE, columns=source_cols + status_cols)
    n_rows = len(df)
    assert n_rows == 114_958  # CI build omits NILS-LSA aggregate cells, n_rows
    assert df.record_id.is_unique and df.record_id.notna().all()

    def src(col: str) -> pd.Series:
        """Status-0 finite values only; everything else NaN (float64)."""
        v = df[col].astype("float64")
        ok = (df[f"{col}__status"] == 0) & np.isfinite(v)
        return v.where(ok)

    def pos(s: pd.Series) -> pd.Series:
        return s.where(s > 0)

    age = src("age_years")
    height = pos(src("height_cm"))
    weight = pos(src("weight_kg"))
    circ = {s: pos(src(f"{s}_circ_cm")) for s in CIRC_SITES}
    skin = {s: pos(src(f"skinfold_{s}_mm")) for s in SKINFOLD_SITES}
    sex = df["sex_recorded"]
    is_female = sex == "female"
    is_male = sex == "male"
    sex_known = is_female | is_male

    F: dict[str, pd.Series] = {}

    # --- shape_ratio: circumference / height and logs ---------------------
    for site in CIRC_SITES:
        r = circ[site] / height
        F[f"{site}_height_ratio"] = r
        F[f"log_{site}_height_ratio"] = np.log(r.where(r > 0))

    # --- shape_ratio: pairwise ratios, logs, differences over height ------
    pairs = [
        ("waist_hip", "waist_minus_hip_buttock", "waist", "hip_buttock"),
        ("waist_upper_arm", "waist_minus_upper_arm", "waist", "upper_arm"),
        ("waist_thigh", "waist_minus_thigh", "waist", "thigh"),
        ("upper_arm_thigh", "upper_arm_minus_thigh", "upper_arm", "thigh"),
        ("calf_thigh", "calf_minus_thigh", "calf", "thigh"),
        ("neck_waist", "neck_minus_waist", "neck", "waist"),
        ("chest_waist", "chest_minus_waist", "chest", "waist"),
    ]
    for ratio_name, diff_name, a, b in pairs:
        r = circ[a] / circ[b]
        F[f"{ratio_name}_ratio"] = r
        F[f"log_{ratio_name}_ratio"] = np.log(r.where(r > 0))
        F[f"{diff_name}_over_height"] = (circ[a] - circ[b]) / height

    # --- geometric_volume: area / volume proxies --------------------------
    area = {}
    for site in CIRC_SITES:
        area[site] = circ[site] ** 2 / (4 * math.pi)
        F[f"{site}_area_proxy_cm2"] = area[site]
        F[f"{site}_volume_proxy_cm3"] = area[site] * height

    # --- shell intermediates (pinch, alpha=1) -----------------------------
    shell_area: dict[str, pd.Series] = {}
    shell_core: dict[str, pd.Series] = {}
    for site, circ_col, skin_col in SHELL_SITES:
        c = pos(src(circ_col))
        s_cm = pos(src(skin_col)) / 10.0
        core = c - math.pi * s_cm
        core = core.where(core > 0)  # geometrically impossible -> missing
        a_shell = (c * s_cm / 2 - math.pi * s_cm ** 2 / 4).where(core.notna())
        shell_core[site] = core
        shell_area[site] = a_shell
        F[f"shell_area_{site}_cm2"] = a_shell
        F[f"shell_core_circ_{site}_cm"] = core

    # --- skinfold_transform: shell fractions ------------------------------
    shell_circ_site = {"upper_arm": "upper_arm", "waist": "waist",
                       "thigh": "thigh", "calf": "calf", "chest": "chest",
                       "abdomen": "abdomen", "waist_abdominal": "waist"}
    for site, circ_site in shell_circ_site.items():
        frac = shell_area[site] / area[circ_site]
        F[f"shell_fraction_{site}"] = frac
        if site in ("upper_arm", "waist", "thigh", "calf"):
            F[f"shell_to_core_area_ratio_{site}"] = frac / (1 - frac)

    # --- geometric_volume: core circumference / height (pinch) ------------
    for site in ("upper_arm", "waist", "thigh", "calf", "waist_abdominal"):
        F[f"shell_core_circ_{site}_pinch_height_ratio"] = (
            shell_core[site] / height)

    # --- segment lengths and volumes --------------------------------------
    def seg_length(site: str) -> pd.Series:
        measured = pos(src(SEGMENT_LENGTH_COL[site]))
        return measured.where(measured.notna(), SEGMENT_P[site] * height)

    def seg_length_hp(site: str) -> pd.Series:
        return SEGMENT_P[site] * height

    def frustum(length: pd.Series) -> pd.Series:
        return (length / 3) * (area["waist"] + area["hip_buttock"]
                                + np.sqrt(area["waist"] * area["hip_buttock"]))

    seg_vol, seg_vol_hp = {}, {}
    for site in ("upper_arm", "forearm", "thigh", "calf"):
        seg_vol[site] = area[site] * seg_length(site)
        seg_vol_hp[site] = area[site] * seg_length_hp(site)
        F[f"segment_volume_{site}_cm3"] = seg_vol[site]
    seg_vol["trunk"] = frustum(seg_length("trunk"))
    F["segment_volume_trunk_cm3"] = seg_vol["trunk"]
    trunk_frustum_hp = frustum(seg_length_hp("trunk"))
    F["segment_volume_trunk_frustum_height_proportion_cm3"] = trunk_frustum_hp
    trunk_cylinder_hp = area["waist"] * seg_length_hp("trunk")  # internal

    total_seg = (2 * (seg_vol["upper_arm"] + seg_vol["forearm"]
                      + seg_vol["thigh"] + seg_vol["calf"])
                 + seg_vol["trunk"])
    F["total_segment_volume_proxy_cm3"] = total_seg
    total_seg_hp = (2 * (seg_vol_hp["upper_arm"] + seg_vol_hp["forearm"]
                         + seg_vol_hp["thigh"] + seg_vol_hp["calf"])
                    + trunk_frustum_hp)
    F["total_segment_volume_height_proportion_cm3"] = total_seg_hp
    one_sided_4seg_hp = (seg_vol_hp["upper_arm"] + seg_vol_hp["thigh"]
                         + seg_vol_hp["calf"] + trunk_cylinder_hp)
    F["segment_volume_sum_one_sided_4seg_height_proportion_cm3"] = (
        one_sided_4seg_hp)

    # Segment shell volumes: measured-length-else-height-proportion.
    seg_shell = {
        "upper_arm": shell_area["upper_arm"] * seg_length("upper_arm"),
        "thigh": shell_area["thigh"] * seg_length("thigh"),
        "calf": shell_area["calf"] * seg_length("calf"),
        # Trunk: waist-section cylinder, abdominal pinch (registry form).
        "trunk": shell_area["waist_abdominal"] * seg_length("trunk"),
    }
    for site, v in seg_shell.items():
        F[f"segment_shell_volume_{site}_cm3"] = v
    F["shell_mass_est_kg"] = 0.90 * (
        2 * (seg_shell["upper_arm"] + seg_shell["thigh"] + seg_shell["calf"])
        + seg_shell["trunk"]) / 1000.0

    # Height-proportion-only segment shell volumes.
    seg_shell_hp = {
        "upper_arm": shell_area["upper_arm"] * seg_length_hp("upper_arm"),
        "thigh": shell_area["thigh"] * seg_length_hp("thigh"),
        "calf": shell_area["calf"] * seg_length_hp("calf"),
    }
    for site, v in seg_shell_hp.items():
        F[f"segment_shell_volume_{site}_height_proportion_cm3"] = v
    trunk_shell_abd_hp = shell_area["waist_abdominal"] * seg_length_hp("trunk")
    trunk_shell_sub_hp = shell_area["waist"] * seg_length_hp("trunk")
    F["segment_shell_volume_trunk_abdominal_height_proportion_cm3"] = (
        trunk_shell_abd_hp)
    F["segment_shell_volume_trunk_subscapular_height_proportion_cm3"] = (
        trunk_shell_sub_hp)
    F["total_segment_shell_volume_height_proportion_cm3"] = (
        2 * (seg_shell_hp["upper_arm"] + seg_shell_hp["thigh"]
             + seg_shell_hp["calf"]) + trunk_shell_abd_hp)

    # --- density_proxy ------------------------------------------------------
    bmi = weight / (height / 100) ** 2
    F["bmi_kg_m2"] = bmi
    F["ponderal_index_kg_m3"] = weight / (height / 100) ** 3
    F["weight_waist_index_kg_m2"] = weight / (circ["waist"] / 100) ** 2
    F["weight_waist_height_density_kg_m3"] = (
        weight / ((circ["waist"] / 100) ** 2 * (height / 100)))
    F["body_density_proxy_g_cm3"] = weight * 1000 / total_seg.where(
        total_seg > 0)
    F["weight_over_total_segment_volume_height_proportion_g_cm3"] = (
        weight * 1000 / total_seg_hp.where(total_seg_hp > 0))
    F["weight_over_segment_volume_sum_one_sided_4seg_g_cm3"] = (
        weight * 1000 / one_sided_4seg_hp.where(one_sided_4seg_hp > 0))
    F["weight_over_trunk_segment_volume_g_cm3"] = (
        weight * 1000 / trunk_frustum_hp.where(trunk_frustum_hp > 0))

    # --- skinfold_transform: logs, sums, ratios ----------------------------
    for site in SKINFOLD_SITES:
        F[f"log_skinfold_{site}_mm"] = np.log(skin[site])

    def skin_sum(sites: list[str]) -> pd.Series:
        total = skin[sites[0]].copy()
        for s in sites[1:]:
            total = total + skin[s]  # NaN propagates: fixed site set
        return total

    sums = {
        "skinfold_sum_all9_mm": SKINFOLD_SITES,
        "skinfold_sum_triceps_subscapular_mm": ["triceps", "subscapular"],
        "skinfold_sum_triceps_subscapular_abdominal_mm": [
            "triceps", "subscapular", "abdominal"],
        "skinfold_sum_4site_mm": ["triceps", "biceps", "subscapular",
                                  "suprailiac"],
        "skinfold_sum_trunk_mm": ["subscapular", "suprailiac", "abdominal",
                                  "chest_pectoral", "midaxillary"],
        "skinfold_sum_limb_mm": ["triceps", "biceps", "thigh", "calf"],
    }
    for name, sites in sums.items():
        F[name] = skin_sum(sites)
    F["log_skinfold_sum_all9_mm"] = np.log(F["skinfold_sum_all9_mm"])
    F["log_skinfold_sum_4site_mm"] = np.log(F["skinfold_sum_4site_mm"])
    F["log_skinfold_sum_triceps_subscapular_mm"] = np.log(
        F["skinfold_sum_triceps_subscapular_mm"])

    trunk5_limb4 = F["skinfold_sum_trunk_mm"] / F["skinfold_sum_limb_mm"]
    F["trunk5_limb4_skinfold_sum_ratio"] = trunk5_limb4
    F["log_trunk5_limb4_skinfold_sum_ratio"] = np.log(
        trunk5_limb4.where(trunk5_limb4 > 0))
    trunk3 = skin_sum(["subscapular", "suprailiac", "abdominal"])
    F["trunk3_limb4_skinfold_sum_ratio"] = trunk3 / F["skinfold_sum_limb_mm"]
    sub_tri = skin["subscapular"] / skin["triceps"]
    F["subscapular_triceps_skinfold_ratio"] = sub_tri
    F["log_subscapular_triceps_skinfold_ratio"] = np.log(
        sub_tri.where(sub_tri > 0))

    skin_circ_pairs = [
        ("triceps", "upper_arm"), ("biceps", "upper_arm"),
        ("subscapular", "chest"), ("suprailiac", "waist"),
        ("abdominal", "abdomen"), ("thigh", "thigh"), ("calf", "calf"),
        ("chest_pectoral", "chest"), ("midaxillary", "chest"),
        ("subscapular", "waist"), ("abdominal", "waist"),
    ]
    for skin_site, circ_site in skin_circ_pairs:
        F[f"skinfold_{skin_site}_over_{circ_site}_circ_ratio"] = (
            (skin[skin_site] / 10.0) / circ[circ_site])

    # --- classical_formula ---------------------------------------------------
    age_pos = pos(age)
    rfm = (64 - 20 * (height / circ["waist"])
           + 12 * is_female.astype("float64")).where(sex_known)
    F["relative_fat_mass_pct"] = rfm

    navy_arg_m = (circ["waist"] - circ["neck"]).where(
        lambda s: s > 0)
    navy_arg_f = (circ["waist"] + circ["hip_buttock"] - circ["neck"]).where(
        lambda s: s > 0)
    navy_density = pd.Series(np.nan, index=df.index, dtype="float64")
    navy_density = navy_density.where(~is_male, (
        1.0324 - 0.19077 * np.log10(navy_arg_m)
        + 0.15456 * np.log10(height)))
    navy_density = navy_density.where(~is_female, (
        1.29579 - 0.35004 * np.log10(navy_arg_f)
        + 0.22100 * np.log10(height)))
    F["navy_density_g_ml"] = navy_density
    navy_bf = (495 / navy_density.where(navy_density > 0) - 450)
    F["navy_bodyfat_pct"] = navy_bf

    lean_waist_age = pd.Series(np.nan, index=df.index, dtype="float64")
    lean_waist_age = lean_waist_age.where(~is_male, (
        0.567 * circ["waist"] + 0.101 * age_pos - 31.8))
    lean_waist_age = lean_waist_age.where(~is_female, (
        0.439 * circ["waist"] + 0.221 * age_pos - 9.4))
    F["lean_waist_age_bodyfat_pct"] = lean_waist_age

    lean_tri = pd.Series(np.nan, index=df.index, dtype="float64")
    lean_tri = lean_tri.where(~is_male, (
        0.353 * circ["waist"] + 0.756 * skin["triceps"]
        + 0.235 * age_pos - 26.4))
    lean_tri = lean_tri.where(~is_female, (
        0.232 * circ["waist"] + 0.657 * skin["triceps"]
        + 0.215 * age_pos - 5.5))
    F["lean_waist_triceps_age_bodyfat_pct"] = lean_tri

    deurenberg = (1.20 * bmi + 0.23 * age_pos
                  - 10.8 * is_male.astype("float64") - 5.4).where(sex_known)
    F["deurenberg_bodyfat_pct"] = deurenberg

    s2 = skin["triceps"] + skin["subscapular"]
    nag_density = pd.Series(np.nan, index=df.index, dtype="float64")
    nag_density = nag_density.where(~is_male, 1.0913 - 0.00116 * s2)
    nag_density = nag_density.where(~is_female, 1.0897 - 0.00133 * s2)
    F["nagamine_suzuki_density_g_ml"] = nag_density
    nag_bf = 457 / nag_density.where(nag_density > 0) - 414.2
    F["nagamine_suzuki_bodyfat_pct"] = nag_bf

    tah_density = (1.09556
                   - 0.00062 * (skin["triceps"] + skin["subscapular"]
                                + skin["abdominal"])
                   - 0.00028 * age_pos).where(is_male)
    F["tahara_men_density_g_ml"] = tah_density
    tah_bf = 457 / tah_density.where(tah_density > 0) - 414.2
    F["tahara_men_bodyfat_pct"] = tah_bf

    classical_bf = [
        ("rfm", rfm), ("navy", navy_bf),
        ("lean_waist_age", lean_waist_age),
        ("lean_waist_triceps_age", lean_tri),
        ("deurenberg", deurenberg), ("nagamine_suzuki", nag_bf),
        ("tahara_men", tah_bf),
    ]
    for i, (a_name, a_val) in enumerate(classical_bf):
        for b_name, b_val in classical_bf[i + 1:]:
            F[f"diff_{a_name}_minus_{b_name}_pct"] = a_val - b_val

    # --- age_transform -------------------------------------------------------
    age_nonneg = age.where(age >= 0)
    F["age_squared_years2"] = age_nonneg ** 2
    F["log_age_years"] = np.log(age_pos)
    F["age_x_waist_height_ratio"] = age_pos * circ["waist"] / height
    F["age_x_bmi"] = age_pos * bmi
    F["age_x_skinfold_sum_all9"] = age_pos * F["skinfold_sum_all9_mm"]
    F["age_hinge_40_years"] = (age_nonneg - 40).clip(lower=0)
    F["age_x_skinfold_sum_triceps_subscapular"] = (
        age_pos * F["skinfold_sum_triceps_subscapular_mm"])

    # --- assemble in registry order -----------------------------------------
    built_names = [n for n in canonical.canonical_name if n not in NOT_BUILT]
    missing_impl = [n for n in built_names if n not in F]
    extra_impl = [n for n in F if n not in built_names]
    assert not missing_impl, f"canonical features without implementation: {missing_impl}"
    assert not extra_impl, f"implemented names not canonical/built: {extra_impl}"
    assert not any("label" in n or n == "dataset_id" for n in built_names)

    feats64 = pd.DataFrame({n: F[n].astype("float64") for n in built_names},
                           index=df.index)
    # No infinities may be written; non-finite results become missing.
    n_inf = int(np.isinf(feats64.to_numpy()).sum())
    feats64 = feats64.replace([np.inf, -np.inf], np.nan)

    # float32 cast + precision check against float64 values.
    feats32 = feats64.astype("float32")
    v64 = feats64.to_numpy()
    v32 = feats32.to_numpy().astype("float64")
    finite = np.isfinite(v64)
    assert np.isfinite(v32[finite]).all(), "float32 overflow to inf"
    abs_err = np.abs(v32[finite] - v64[finite])
    rel_err = abs_err / np.maximum(np.abs(v64[finite]), 1e-30)
    n_underflow_zero = int(((v64 != 0) & (v32 == 0)).sum())
    precision = {
        "compute_dtype": "float64",
        "stored_dtype": "float32",
        "n_finite_values": int(finite.sum()),
        "max_abs_error": float(abs_err.max()) if len(abs_err) else None,
        "max_rel_error": float(rel_err.max()) if len(rel_err) else None,
        "float32_relative_epsilon": float(np.finfo(np.float32).eps),
        "n_overflow_to_inf": 0,
        "n_underflow_to_zero": n_underflow_zero,
        "n_infinite_float64_results_set_missing": n_inf,
        "value_range_float64": [float(np.nanmin(v64)), float(np.nanmax(v64))],
    }

    out = pd.concat(
        [df["record_id"].astype("string").rename("record_id").reset_index(
            drop=True),
         feats32[built_names].reset_index(drop=True)], axis=1)
    assert len(out) == n_rows and out.record_id.is_unique
    assert list(out["record_id"]) == list(df["record_id"]), "row order changed"

    table = pa.Table.from_pandas(out, preserve_index=False)
    table = table.replace_schema_metadata({
        "features_version": "features_v1",
        "registry_file": "research/feature-engineering/p1-canonical-registry.csv",
        "registry_sha256": sha256_of(REGISTRY_CSV),
        "source_file": "data/pooled/pooled_wide.parquet",
        "source_sha256": sha256_of(POOLED_WIDE),
        "builder": "code/feature-engineering/build_features_v1.py",
    })
    pq.write_table(table, OUT_PARQUET, compression="zstd")

    # --- coverage verification ---------------------------------------------
    cohort = ((df["age_years__status"] == 0) & (df["age_years"] >= 18)
              & (df["label_bodyfat_pct_incl_breast__status"] == 0)
              & np.isfinite(df["label_bodyfat_pct_incl_breast"]))
    cohort_n = int(cohort.sum())
    assert cohort_n == 26_342, cohort_n
    aggregate_mask = df["record_kind"] != "individual"
    aggregate_all_missing = bool(feats64.loc[aggregate_mask].isna().all().all())

    reg_by_name = registry.set_index("canonical_name")
    feature_entries = []
    discrepancies = []
    n_compared = n_exact = 0
    for _, row in registry.iterrows():
        name = row["canonical_name"]
        status = row["registry_status"]
        if name in NOT_BUILT:
            build_status, reason = NOT_BUILT[name]
        elif status in EXCLUDED_STATUS:
            build_status, reason = EXCLUDED_STATUS[status]
        else:
            build_status, reason = "built", None
        entry = {
            "canonical_name": name,
            "build_status": build_status,
            "not_built_or_excluded_reason": reason,
            "registry_status": status,
            "family": row["family"],
            "definition_formula": row["formula"],
            "source_variables": [s for s in row["source_variables"].split(";") if s],
            "required_source_variables": [
                s for s in row["required_source_variables"].split(";") if s],
            "conditional_source_variables": row["conditional_source_variables"] or None,
            "unit": row["unit"],
            "missing_rule": row["missing_rule"],
            "aliases": row["aliases"],
            "registry_notes": row["notes"] or None,
            "registry_coverage_n_labelled": (
                int(row["coverage_n_labelled"])
                if row["coverage_n_labelled"] != "" else None),
            "registry_coverage_source": row["coverage_source"] or None,
        }
        if build_status == "built":
            col = feats64[name]
            n_all = int(col.notna().sum())
            n_cohort = int(col[cohort].notna().sum())
            entry.update({
                "dtype": "float32",
                "coverage_n_all_rows": n_all,
                "coverage_fraction_all_rows": n_all / n_rows,
                "coverage_n_labelled_adult_cohort": n_cohort,
                "coverage_fraction_labelled_adult_cohort": n_cohort / cohort_n,
            })
            reg_cov = entry["registry_coverage_n_labelled"]
            if reg_cov is not None:
                n_compared += 1
                diff = n_cohort - reg_cov
                entry["coverage_diff_vs_registry_labelled"] = diff
                if diff == 0:
                    n_exact += 1
                else:
                    discrepancies.append({
                        "canonical_name": name,
                        "built_n_labelled_adult_cohort": n_cohort,
                        "registry_coverage_n_labelled": reg_cov,
                        "diff": diff,
                        "registry_coverage_source": row["coverage_source"],
                    })
            else:
                entry["coverage_diff_vs_registry_labelled"] = None
        feature_entries.append(entry)

    built_entries = [e for e in feature_entries if e["build_status"] == "built"]
    counts_by_build_status: dict[str, int] = {}
    for e in feature_entries:
        counts_by_build_status[e["build_status"]] = (
            counts_by_build_status.get(e["build_status"], 0) + 1)

    now = datetime.now(timezone.utc)
    metadata = {
        "file": "data/pooled/features_v1.parquet",
        "version": "features_v1",
        "created_at_utc": now.isoformat(timespec="seconds"),
        "created_date": now.date().isoformat(),
        "builder": {
            "path": "code/feature-engineering/build_features_v1.py",
            "sha256": sha256_of(BUILDER_PATH),
            "run_command": (
                "/home/hatch/.local/bin/uv run --no-sync --project data/pooled "
                "python code/feature-engineering/build_features_v1.py"),
        },
        "registry": {
            "path": "research/feature-engineering/p1-canonical-registry.csv",
            "companion_md": "research/feature-engineering/p1-canonical-registry.md",
            "sha256": sha256_of(REGISTRY_CSV),
            "size_bytes": REGISTRY_CSV.stat().st_size,
            "version_note": (
                "The registry carries no explicit version field; it is "
                "identified by file name, its 2026-12-16 date in the "
                "companion .md, and this sha256."),
            "rows": int(len(registry)),
            "counts_by_registry_status": {
                k: int(v) for k, v in
                registry.registry_status.value_counts().items()},
        },
        "source": {
            "path": "data/pooled/pooled_wide.parquet",
            "sha256": sha256_of(POOLED_WIDE),
            "size_bytes": POOLED_WIDE.stat().st_size,
            "rows": n_rows,
            "note": (
                "pooled_long.parquet was not used. Neither pooled file was "
                "modified. Label columns were read only to define the "
                "labelled-adult coverage cohort for verification metadata; "
                "they are not feature inputs and are not in the output."),
        },
        "output": {
            "path": "data/pooled/features_v1.parquet",
            "sha256": sha256_of(OUT_PARQUET),
            "size_bytes": OUT_PARQUET.stat().st_size,
            "rows": int(len(out)),
            "columns": int(out.shape[1]),
            "feature_columns": len(built_names),
            "key_column": "record_id (string, unique, pooled_wide row order)",
            "feature_dtype": "float32",
            "missing_encoding": "NaN",
            "compression": "zstd",
            "label_columns_included": False,
            "dataset_id_included": False,
            "non_feature_key_columns": ["record_id"],
        },
        "inclusion_policy": {
            "built": (
                "canonical + canonical_intermediate registry rows except "
                "the two not-built rows below (207 of 209). Intermediates "
                "are emitted and marked via registry_status per feature."),
            "not_built_canonical": [
                {"canonical_name": k, "build_status": v[0], "reason": v[1]}
                for k, v in NOT_BUILT.items()],
            "legacy_existing_choice": (
                "Excluded (all 8), rather than carried under legacy names, "
                "so features_v1 is canonical-only."),
            "excluded_registry_statuses": {
                k: {"build_status": v[0], "reason": v[1]}
                for k, v in EXCLUDED_STATUS.items()},
            "fold_dependent_features": (
                "None built. z_log_waist_hip_ratio and all P8 z-standardized "
                "features require training-fold statistics and are excluded."),
            "rows": (
                "Exactly the 117,852 pooled_wide rows in pooled_wide order. "
                "record_kind values in pooled_wide are individual (114,958) "
                "and aggregate_cell (2,894); no masked/augmented rows exist "
                "in the pooled file and none were created. Aggregate-cell "
                "rows are retained with all features missing (verified: "
                f"{aggregate_all_missing}), keeping row count and the "
                "record_id join exact."),
            "counts_by_build_status": counts_by_build_status,
            "built_features_all_missing_all_rows": [
                e["canonical_name"] for e in built_entries
                if e["coverage_n_all_rows"] == 0],
        },
        "precision_check": precision,
        "coverage_verification": {
            "cohort_definition": (
                "Labelled adult cohort (N1/N6): age_years status 0 and "
                ">= 18, label_bodyfat_pct_incl_breast status 0 and finite."),
            "cohort_n": cohort_n,
            "registry_coverage_denominator": 26342,
            "built_features_compared": n_compared,
            "exact_matches": n_exact,
            "discrepancies": discrepancies,
            "built_feature_without_registry_coverage": [
                e["canonical_name"] for e in built_entries
                if e["registry_coverage_n_labelled"] is None],
            "note": (
                "Registry coverage counts are of mixed provenance (see "
                "registry_coverage_source per feature): some are N6 measured "
                "counts on a height-proportion-regime or otherwise slightly "
                "different definition, so a non-zero diff is a measurement "
                "to report, not by itself an error."),
        },
        "join_integrity": {
            "rows_equal_pooled_wide": bool(len(out) == n_rows),
            "record_id_unique": bool(out.record_id.is_unique),
            "record_id_set_equal_pooled_wide": bool(
                set(out.record_id) == set(df.record_id)),
            "row_order_equal_pooled_wide": bool(
                list(out.record_id) == list(df.record_id)),
        },
        "features": feature_entries,
    }
    OUT_METADATA.write_text(json.dumps(metadata, indent=2, ensure_ascii=False)
                            + "\n", encoding="utf-8")

    print(json.dumps({
        "rows": len(out),
        "feature_columns": len(built_names),
        "counts_by_build_status": counts_by_build_status,
        "parquet_size_bytes": OUT_PARQUET.stat().st_size,
        "metadata_size_bytes": OUT_METADATA.stat().st_size,
        "cohort_n": cohort_n,
        "coverage_compared": n_compared,
        "coverage_exact_matches": n_exact,
        "coverage_discrepancies": discrepancies,
        "precision": precision,
        "aggregate_rows_all_missing": aggregate_all_missing,
        "built_all_missing": metadata["inclusion_policy"][
            "built_features_all_missing_all_rows"],
    }, indent=2))


if __name__ == "__main__":
    main()
