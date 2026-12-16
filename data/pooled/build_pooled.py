#!/usr/bin/env python3
"""T11 pooled dataset builder (body-fat tabular ML).

Builds, under data/pooled/:
  pooled_wide.parquet   Layer B wide table (schema/variables.csv, 188 vars
                        + <var>__status columns + documented extra_* columns)
  pooled_long.parquet   Layer A long observation store (observed values only;
                        aggregate cells carry agg_mean/sd/n)
  summary_label_n.csv, missingness_patterns.csv, status_counts.csv
  raw/download_manifest.csv (URLs + SHA-256 of downloaded raw files)

Rules (schema/schema.md, data/nhanes/INVENTORY.md):
  * Missingness preserved with status codes 0/1/2/3/5/6/7/9/10.
  * NHANES 1999-2006 DXA is a multiple-imputation release: a label is stored
    only when its imputation indicator == 0 (measured). Imputed values are
    never stored in the value column; they get status 9 and mask=False.
    The 5 MI records are never averaged (first record's indicators/values
    are used only to determine measured-vs-imputed; measured records are
    identical across the 5).
  * 2017-Mar2020 pre-pandemic files are excluded (contain 2017-2018 people).
  * NILS-LSA aggregates enter as aggregate_cell rows (marginals excluded),
    never as pseudo-individuals.
  * dataset_id / device / protocol are calibration keys, never features.
  * Shell features computed only from status-0 inputs (alpha=1 pinch form).

Downloads (--download): ANSUR II, BodyM (tabular CSVs only, no images),
StatLib, bdims. Sequential, one domain at a time, httpx only. Files already
present in raw/ are kept. No account/registration/application/payment.

KNHANES extension point: see load_knhanes() and README.md. Rows are not
included (not acquired); the schema/builder accept dataset_id='knhanes'.

Run:  /home/hatch/.local/bin/uv run python build_pooled.py [--download]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import ssl
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # body-fat-cnn/
POOLED = Path(__file__).resolve().parent           # data/pooled/
RAW = POOLED / "raw"                               # downloads live here

CONFIG = {
    # Configurable defaults recorded as assumptions (see README.md).
    "visceral_primary_label": "label_vat_area_cm2",   # VAT area cm2, L4-L5/umbilical
    "breast_excluded_denominator": "weight_minus_breast_mass",  # men unchanged
    "adult_primary_min_age": 18,   # younger rows kept, flagged extra_adult_primary_flag
    "bia_optional_masked_group": False,  # off by default; no BIA source pooled
    "ancestry_flag": False,              # off by default; covariate carried, not forced
    "label_mask_max_tier": 3,            # tiers 1-3 enter label loss by default
    "shell_pinch_alpha": 1.0,
    "shell_fat_density_g_cm3": 0.90,
    "segment_lengths": "measured_only",  # no height-proportion lengths (U-13 open)
}

# ---------------------------------------------------------------- schema ---
_schema = pd.read_csv(ROOT / "schema" / "variables.csv")
SCHEMA_VARS = list(_schema.variable)
SCHEMA_TYPE = dict(zip(_schema.variable, _schema.type))
SCHEMA_GROUP = dict(zip(_schema.variable, _schema.group))

# Variables that carry a <var>__status column in the wide table:
# every numeric measurement / label / derived variable, plus age/survey weight.
STATUS_VARS = [
    v for v in SCHEMA_VARS
    if SCHEMA_TYPE[v] in ("float", "integer")
    and v not in ("measurement_year", "agg_n", "agg_mean", "agg_sd",
                  "label_tier_bodyfat", "label_tier_vat")
]
DERIVED_VARS = [v for v in STATUS_VARS
                if SCHEMA_GROUP[v].startswith("derived")]
LABEL_VARS = [
    "label_bodyfat_pct_incl_breast", "label_bodyfat_pct_excl_breast",
    "label_fat_mass_kg", "label_lean_soft_tissue_kg", "label_fat_free_mass_kg",
    "label_bone_mineral_content_kg", "label_body_density_g_ml",
    "label_appendicular_lean_kg", "label_trunk_fat_mass_kg",
    "label_trunk_fat_pct_of_trunk", "label_trunk_fat_pct_of_total_fat",
    "label_trunk_lean_kg", "label_arm_fat_mass_kg", "label_leg_fat_mass_kg",
    "label_arm_lean_kg", "label_leg_lean_kg", "label_android_fat_mass_kg",
    "label_gynoid_fat_mass_kg", "label_android_gynoid_fat_ratio",
    "label_head_fat_mass_kg", "label_vat_area_cm2", "label_sat_area_cm2",
    "label_vat_volume_cm3", "label_sat_volume_cm3", "label_vat_mass_kg",
    "label_sat_mass_kg", "label_vat_sat_area_ratio",
    "label_vat_share_abdominal_fat_pct", "label_vat_mass_pct_body_mass",
]
EXTRA_VARS = [
    "extra_adult_primary_flag", "extra_android_fat_pct",
    "extra_android_fat_pct__status", "extra_gynoid_fat_pct",
    "extra_gynoid_fat_pct__status", "extra_subtotal_fat_pct_excl_head",
    "extra_subtotal_fat_pct_excl_head__status", "extra_qc_flag",
    "extra_skinfold_site_set", "extra_shell_site_set",
    "extra_agg_source_variable", "extra_agg_method",
]

LONG_ROWS: list[dict] = []


_ROW_TEMPLATE = None


def new_row(dataset_id, cycle, record_id, protocol_vars=()):
    """Wide row with structural (1) default; protocol vars default to
    measured-missing (2); derived vars default to not-computable (7)."""
    global _ROW_TEMPLATE
    if _ROW_TEMPLATE is None:
        t = {v: None for v in SCHEMA_VARS}
        t.update({f"{v}__status": 1 for v in STATUS_VARS})
        t.update({v: None for v in EXTRA_VARS})
        _ROW_TEMPLATE = t
    row = dict(_ROW_TEMPLATE)
    for v in protocol_vars:
        if v in STATUS_VARS:
            row[f"{v}__status"] = 2
    for v in DERIVED_VARS:
        row[f"{v}__status"] = 7
    row["extra_android_fat_pct__status"] = 1
    row["extra_gynoid_fat_pct__status"] = 1
    row["extra_subtotal_fat_pct_excl_head__status"] = 1
    row.update(
        record_id=record_id, dataset_id=dataset_id, dataset_cycle_wave=cycle,
        record_kind="individual", split_group_key=dataset_id,
        calibration_group_key=f"{dataset_id}|{cycle}",
        breast_representation="none",
        mask_label_bodyfat_pct_incl_breast=False,
        mask_label_bodyfat_pct_excl_breast=False, mask_label_trunk_fat=False,
        mask_label_vat=False, mask_label_sat=False, mask_label_lean_mass=False,
    )
    return row


def set_val(row, var, value, source_name=None, unit_source=None,
            value_source=None, method_variant=None):
    """Store an observed (status 0) value + Layer A long record."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    row[var] = value
    if var in STATUS_VARS:
        row[f"{var}__status"] = 0
    LONG_ROWS.append({
        "record_id": row["record_id"], "dataset_id": row["dataset_id"],
        "dataset_cycle_wave": row["dataset_cycle_wave"],
        "record_kind": row["record_kind"], "variable": var,
        "value_canonical": float(value) if isinstance(value, (int, float, np.floating)) else None,
        "value_source": (float(value_source) if value_source is not None
                         else (float(value) if isinstance(value, (int, float, np.floating)) else None)),
        "unit_source": unit_source, "status": 0,
        "source_variable_name": source_name or var,
        "method_site_variant": method_variant,
        "device_id": row.get("device_id"),
        "protocol_version": row.get("protocol_version"),
        "agg_sd": None, "agg_n": None, "dimension_code": None,
    })
    return True


def set_status(row, var, code):
    if var in STATUS_VARS:
        row[f"{var}__status"] = code
        if code != 0:
            row[var] = None


def fix_zero(x):
    """SAS XPORT trap: pandas reads IBM-float 0 as ~5.4e-79."""
    if isinstance(x, (int, float, np.floating)) and abs(x) < 1e-30:
        return 0.0
    return x


def _nn(v):
    return v is not None and v == v


def _na(v):
    return v is None or v != v


def read_xpt(path):
    df = pd.read_sas(path, format="xport")
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].mask(df[c].notna() & (df[c].abs() < 1e-30), 0.0)
    return df


# -------------------------------------------------------------- downloads ---
DOWNLOADS = [  # (relative path under raw/, URL) -- sequential, one domain each
    ("ANSUR_II_MALE_Public.csv",
     "https://tools.openlab.psu.edu/publicData/ANSUR_II_MALE_Public.csv"),
    ("ANSUR_II_FEMALE_Public.csv",
     "https://tools.openlab.psu.edu/publicData/ANSUR_II_FEMALE_Public.csv"),
    ("bodym/train_hwg_metadata.csv",
     "https://amazon-bodym.s3.us-west-2.amazonaws.com/train/hwg_metadata.csv"),
    ("bodym/train_measurements.csv",
     "https://amazon-bodym.s3.us-west-2.amazonaws.com/train/measurements.csv"),
    ("bodym/testA_hwg_metadata.csv",
     "https://amazon-bodym.s3.us-west-2.amazonaws.com/testA/hwg_metadata.csv"),
    ("bodym/testA_measurements.csv",
     "https://amazon-bodym.s3.us-west-2.amazonaws.com/testA/measurements.csv"),
    ("bodym/testB_hwg_metadata.csv",
     "https://amazon-bodym.s3.us-west-2.amazonaws.com/testB/hwg_metadata.csv"),
    ("bodym/testB_measurements.csv",
     "https://amazon-bodym.s3.us-west-2.amazonaws.com/testB/measurements.csv"),
    ("statlib_bodyfat.txt", "https://lib.stat.cmu.edu/datasets/bodyfat"),
    ("bdims.csv", "https://www.openintro.org/data/csv/bdims.csv"),
]


def download_missing():
    """Sequential httpx downloads (never urllib, never parallel)."""
    import httpx
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    verify = (ssl.create_default_context(cafile=os.environ["SSL_CERT_FILE"])
              if os.environ.get("SSL_CERT_FILE") else True)
    # trust_env=False: NO_PROXY may hold bare IPv6 literals httpx cannot parse.
    with httpx.Client(timeout=60, follow_redirects=True, trust_env=False,
                      proxy=proxy, verify=verify) as client:
        for rel, url in DOWNLOADS:
            out = RAW / rel
            if out.exists() and out.stat().st_size > 0:
                print(f"keep {rel}")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            r = client.get(url)
            print(rel, r.status_code, len(r.content))
            r.raise_for_status()
            out.write_bytes(r.content)


def write_download_manifest():
    rows = []
    for rel, url in DOWNLOADS:
        p = RAW / rel
        rows.append({
            "file": f"raw/{rel}", "url": url,
            "bytes": p.stat().st_size if p.exists() else None,
            "sha256": (hashlib.sha256(p.read_bytes()).hexdigest()
                       if p.exists() else None),
            "status": "present" if p.exists() else "missing",
        })
    pd.DataFrame(rows).to_csv(RAW / "download_manifest.csv", index=False)
    return rows


# ----------------------------------------------------------------- NHANES ---
NHANES_CYCLES = [  # (cycle label, file suffix, midpoint year); pre-pandemic excluded
    ("1999-2000", "", 2000), ("2001-2002", "_B", 2002),
    ("2003-2004", "_C", 2004), ("2005-2006", "_D", 2006),
    ("2007-2008", "_E", 2008), ("2009-2010", "_F", 2010),
    ("2011-2012", "_G", 2012), ("2013-2014", "_H", 2014),
    ("2015-2016", "_I", 2016), ("2017-2018", "_J", 2018),
    ("2021-2023", "_L", 2022),
]
DXA_CYCLES = {"1999-2000", "2001-2002", "2003-2004", "2005-2006",
              "2011-2012", "2013-2014", "2015-2016", "2017-2018"}
AG_CYCLES = {"2003-2004", "2005-2006", "2011-2012", "2013-2014",
             "2015-2016", "2017-2018"}
VAT_CYCLES = {"2011-2012", "2013-2014", "2015-2016", "2017-2018"}
EARLY_CYCLES = {"1999-2000", "2001-2002", "2003-2004", "2005-2006"}

# BMX source -> (schema var, unit_source)
BMX_MAP = {
    "BMXWT": ("weight_kg", "kg"), "BMXHT": ("height_cm", "cm"),
    "BMXWAIST": ("waist_circ_cm", "cm"), "BMXHIP": ("hip_buttock_circ_cm", "cm"),
    "BMXARMC": ("upper_arm_circ_cm", "cm"),
    "BMXARML": ("upper_arm_length_cm", "cm"),
    "BMXLEG": ("thigh_length_cm", "cm"),  # upper leg length
    "BMXTHICR": ("thigh_circ_cm", "cm"), "BMXCALF": ("calf_circ_cm", "cm"),
    "BMXHEAD": ("head_circ_cm", "cm"),
    "BMXTRI": ("skinfold_triceps_mm", "mm"),
    "BMXSUB": ("skinfold_subscapular_mm", "mm"),
    "BMDAVSAD": ("abdominal_depth_cm", "cm"),  # sagittal abdominal diameter
}
# DXX label source -> (schema var, divisor to canonical unit, imputation family)
DXX_MAP = {
    "DXDTOPF": ("label_bodyfat_pct_incl_breast", 1, "total"),
    "DXDTOFAT": ("label_fat_mass_kg", 1000, "total"),
    "DXDTOLE": ("label_lean_soft_tissue_kg", 1000, "total"),
    "DXDTOLI": ("label_fat_free_mass_kg", 1000, "total"),
    "DXDTOBMC": ("label_bone_mineral_content_kg", 1000, "total"),
    "DXXHEFAT": ("label_head_fat_mass_kg", 1000, "head"),
    "DXXTRFAT": ("label_trunk_fat_mass_kg", 1000, "trunk"),
    "DXDTRPF": ("label_trunk_fat_pct_of_trunk", 1, "trunk"),
    "DXDTRLE": ("label_trunk_lean_kg", 1000, "trunk"),
}
# summed left+right regional labels: schema var -> (sources, family)
DXX_SUM_MAP = {
    "label_arm_fat_mass_kg": (["DXXLAFAT", "DXXRAFAT"], "arm"),
    "label_leg_fat_mass_kg": (["DXXLLFAT", "DXXRLFAT"], "leg"),
    "label_arm_lean_kg": (["DXDLALE", "DXDRALE"], "arm"),
    "label_leg_lean_kg": (["DXDLLLE", "DXDRLLE"], "leg"),
}
IMPUTATION_INDICATORS = {  # family -> indicator columns (any != 0 => imputed)
    "total": ["DXITOT", "DXITOTST", "DXITOTBN"],
    "trunk": ["DXITR"], "head": ["DXIHE"],
    "arm": ["DXILA", "DXIRA"], "leg": ["DXILL", "DXIRL"],
}


def dxa_eligible(cycle, age):
    if cycle not in DXA_CYCLES or age is None or pd.isna(age):
        return False
    if age < 8:
        return False
    if cycle == "2005-2006" and age > 69:
        return False
    if cycle in VAT_CYCLES and age > 59:
        return False
    return True


def load_nhanes():
    raw = ROOT / "data" / "nhanes" / "raw"
    rows = []
    for cycle, suffix, mid_year in NHANES_CYCLES:
        demo = read_xpt(raw / f"DEMO{suffix}.XPT")
        demo = demo[demo["RIDSTATR"] == 2]  # examined only
        demo = demo[[c for c in ("SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH1",
                                 "RIDRETH3", "RIDEXPRG", "WTMEC2YR")
                     if c in demo.columns]]
        bmx = read_xpt(raw / f"BMX{suffix}.XPT")
        bmx = bmx[[c for c in ["SEQN", *BMX_MAP] if c in bmx.columns]]
        bmx_cols = set(bmx.columns)
        demo = demo.merge(bmx, on="SEQN", how="left", suffixes=("", "_bmx"))
        if cycle in DXA_CYCLES:
            dxx = read_xpt(raw / f"DXX{suffix}.XPT")
            if "_MULT_" in dxx.columns:  # MI release: keep 1 record/person
                dxx = dxx[dxx["_MULT_"] == 1]
            keep = (["SEQN", "DXAEXSTS", "DXDSTPF", *DXX_MAP]
                    + [c for srcs, _ in DXX_SUM_MAP.values() for c in srcs]
                    + [c for cols in IMPUTATION_INDICATORS.values() for c in cols])
            dxx = dxx[[c for c in dict.fromkeys(keep) if c in dxx.columns]].copy()
            dxx["_in_dxx"] = 1.0
            demo = demo.merge(dxx, on="SEQN", how="left", suffixes=("", "_dxx"))
        if cycle in AG_CYCLES:
            ag = read_xpt(raw / f"DXXAG{suffix}.XPT")
            ag = ag[[c for c in ("SEQN", "DXXANFM", "DXXGYFM", "DXXAGRAT",
                                 "DXXAPFAT", "DXXGPFAT", "DXXVFATA", "DXXSATA",
                                 "DXXVFATV", "DXXSATV", "DXXVFATM", "DXXSATM")
                     if c in ag.columns]].copy()
            ag["_in_ag"] = 1.0
            demo = demo.merge(ag, on="SEQN", how="left", suffixes=("", "_ag"))
        demo_cols = set(demo.columns)
        for d in demo.to_dict("records"):
            seqn = int(d["SEQN"])
            protocol = [v for src, (v, _) in BMX_MAP.items() if src in bmx_cols]
            protocol += ["age_years", "survey_weight"]
            row = new_row("nhanes", cycle, f"nhanes:{cycle}:{seqn}", protocol)
            row.update(country_of_measurement="US", athlete_status="general_population",
                       measurement_year=mid_year, circumference_method="tape_measured",
                       height_method="stadiometer", weight_method="scale_measured",
                       waist_site_code="iliac_crest", hip_site_code="max_buttock",
                       upper_arm_site_code="midpoint_relaxed",
                       thigh_site_code="mid_thigh", calf_site_code="maximal",
                       measurement_side="right",
                       protocol_version=f"nhanes_bmx_{cycle}",
                       device_id=("hologic_qdr4500a" if cycle in EARLY_CYCLES
                                  else "hologic_discovery_a" if cycle in DXA_CYCLES
                                  else None),
                       software_version=("apex_4.0_bca" if cycle in VAT_CYCLES else None))
            sex = {1: "male", 2: "female"}.get(fix_zero(d["RIAGENDR"]))
            row["sex_recorded"] = sex
            age = d["RIDAGEYR"]
            set_val(row, "age_years", float(age), "RIDAGEYR", "years")
            if "WTMEC2YR" in demo_cols and _nn(d.get("WTMEC2YR")):
                set_val(row, "survey_weight", float(d["WTMEC2YR"]), "WTMEC2YR")
            # ancestry: RIDRETH3 (2011+) preferred, else RIDRETH1; source kept
            reth = None
            for col in ("RIDRETH3", "RIDRETH1"):
                if col in demo_cols and _nn(d.get(col)):
                    reth = (col, int(fix_zero(d[col])))
                    break
            if reth:
                row["ancestry_ethnicity_source_code"] = f"{reth[0]}={reth[1]}"
                row["ancestry_ethnicity_harmonised"] = {
                    1: "hispanic_latino_any", 2: "hispanic_latino_any",
                    3: "european_ancestry", 4: "african_ancestry",
                }.get(reth[1], "mixed_or_other")  # incl. NH Asian (no coarse slot)
            preg = d.get("RIDEXPRG")
            if sex == "male":
                row["pregnancy_status"] = "not_applicable"
                row["menopausal_status"] = "not_applicable"
                row["breast_representation"] = "not_applicable"
            elif _nn(preg) and fix_zero(preg) == 1:
                row["pregnancy_status"] = "pregnant"
            elif _nn(preg) and fix_zero(preg) == 2:
                row["pregnancy_status"] = "not_pregnant"
            else:
                row["pregnancy_status"] = "unknown"
            # anthropometry
            for src, (var, unit) in BMX_MAP.items():
                if src in bmx_cols and _nn(d.get(src)):
                    set_val(row, var, float(d[src]), src, unit)
            # ---- DXA labels
            label_vars = [v for v, _, _ in DXX_MAP.values()] + list(DXX_SUM_MAP)
            if cycle not in DXA_CYCLES:
                for v in label_vars:
                    set_status(row, v, 1)
            elif not dxa_eligible(cycle, age):
                for v in label_vars:
                    set_status(row, v, 5)  # eligibility-excluded (age cap)
            elif _na(d.get("_in_dxx")):
                code = 3 if row["pregnancy_status"] == "pregnant" else 2
                for v in label_vars:
                    set_status(row, v, code)
            else:
                x = d
                exam = fix_zero(x.get("DXAEXSTS", np.nan))
                for src, (var, div, family) in DXX_MAP.items():
                    _nhanes_label(row, x, [src], var, div, family, exam)
                for var, (srcs, family) in DXX_SUM_MAP.items():
                    _nhanes_label(row, x, srcs, var, 1000, family, exam)
                if _nn(x.get("DXDSTPF")) and _measured(x, "total"):
                    row["extra_subtotal_fat_pct_excl_head"] = float(x["DXDSTPF"])
                    row["extra_subtotal_fat_pct_excl_head__status"] = 0
                elif _nn(x.get("DXDSTPF")):
                    row["extra_subtotal_fat_pct_excl_head__status"] = 9
            if row["label_bodyfat_pct_incl_breast"] is not None:
                row["label_method_bodyfat"] = "dxa"
                row["label_tier_bodyfat"] = 2
            # ---- android/gynoid + VAT/SAT
            ag_vars = ["label_android_fat_mass_kg", "label_gynoid_fat_mass_kg",
                       "label_android_gynoid_fat_ratio"]
            vat_vars = ["label_vat_area_cm2", "label_sat_area_cm2",
                        "label_vat_volume_cm3", "label_sat_volume_cm3",
                        "label_vat_mass_kg", "label_sat_mass_kg"]
            if cycle not in AG_CYCLES:
                for v in ag_vars + vat_vars:
                    set_status(row, v, 1)
            elif not dxa_eligible(cycle, age):
                for v in ag_vars + vat_vars:
                    set_status(row, v, 5)
            elif _na(d.get("_in_ag")):
                code = 3 if row["pregnancy_status"] == "pregnant" else 2
                for v in ag_vars + vat_vars:
                    set_status(row, v, code)
            else:
                a = d
                for src, var, div in [("DXXANFM", "label_android_fat_mass_kg", 1000),
                                      ("DXXGYFM", "label_gynoid_fat_mass_kg", 1000),
                                      ("DXXAGRAT", "label_android_gynoid_fat_ratio", 1)]:
                    if _nn(a.get(src)):
                        set_val(row, var, float(a[src]) / div, src, "g" if div else "ratio")
                    else:
                        set_status(row, var, 2)
                for src, extra in [("DXXAPFAT", "extra_android_fat_pct"),
                                   ("DXXGPFAT", "extra_gynoid_fat_pct")]:
                    if _nn(a.get(src)):
                        row[extra] = float(a[src])
                        row[f"{extra}__status"] = 0
                    else:
                        row[f"{extra}__status"] = 2
                if cycle not in VAT_CYCLES:
                    for v in vat_vars:
                        set_status(row, v, 1)
                else:
                    for src, var, div, unit in [
                            ("DXXVFATA", "label_vat_area_cm2", 1, "cm2"),
                            ("DXXSATA", "label_sat_area_cm2", 1, "cm2"),
                            ("DXXVFATV", "label_vat_volume_cm3", 1, "cm3"),
                            ("DXXSATV", "label_sat_volume_cm3", 1, "cm3"),
                            ("DXXVFATM", "label_vat_mass_kg", 1000, "g"),
                            ("DXXSATM", "label_sat_mass_kg", 1000, "g")]:
                        if _nn(a.get(src)):
                            set_val(row, var, float(a[src]) / div, src, unit)
                        else:
                            set_status(row, var, 2)
                    if row["label_vat_area_cm2"] is not None:
                        row.update(label_method_vat="dxa_estimated", label_tier_vat=3,
                                   vat_measurement_level="l4_l5")
            rows.append(row)
        print(f"nhanes {cycle}: {len(demo)} examined rows")
    return rows


def _measured(x, family):
    """True iff no imputation indicator for this family is non-zero.
    Late cycles have no indicators -> measured."""
    for col in IMPUTATION_INDICATORS[family]:
        if col in x and _nn(x.get(col)) and fix_zero(x[col]) != 0:
            return False
    return True


def _nhanes_label(row, x, srcs, var, div, family, exam_status):
    vals = [x.get(s) for s in srcs]
    if all(_nn(v) for v in vals):
        if _measured(x, family):
            set_val(row, var, float(sum(vals)) / div, "+".join(srcs),
                    "g" if div == 1000 else "pct")
        else:
            set_status(row, var, 9)  # source-imputed: value never stored
    else:
        # missing label: pregnancy (3) / table limits (4,5) / other (2)
        code = {3: 3, 4: 5, 5: 5}.get(exam_status, 2)
        set_status(row, var, code)


# ---------------------------------------------------------------- ANSUR II ---
ANSUR_MAP = {  # source (mm) -> schema var (cm)
    "stature": "height_cm", "sittingheight": "sitting_height_cm",
    "neckcircumference": "neck_circ_cm",
    "shouldercircumference": "shoulder_circ_cm",
    "chestcircumference": "chest_circ_cm",
    "waistcircumference": "waist_circ_cm",       # omphalion level
    "buttockcircumference": "hip_buttock_circ_cm",
    "bicepscircumferenceflexed": "upper_arm_circ_cm",   # flexed, not MUAC
    "forearmcircumferenceflexed": "forearm_circ_cm",
    "wristcircumference": "wrist_circ_cm",
    "thighcircumference": "thigh_circ_cm",
    "calfcircumference": "calf_circ_cm",
    "anklecircumference": "ankle_circ_cm",
    "headcircumference": "head_circ_cm",
    "shoulderelbowlength": "upper_arm_length_cm",
    "radialestylionlength": "forearm_length_cm",
    "functionalleglength": "leg_length_cm",
    "biacromialbreadth": "shoulder_breadth_cm",
    "hipbreadth": "hip_breadth_cm", "chestdepth": "chest_depth_cm",
    "waistdepth": "abdominal_depth_cm",
}
ANSUR_DEMO = {"subjectid", "SubjectId", "Gender", "Date", "Installation",
              "Component", "Branch", "PrimaryMOS", "SubjectsBirthLocation",
              "SubjectNumericRace", "Ethnicity", "DODRace", "Age", "Heightin",
              "Weightlbs", "WritingPreference", "weightkg"}


def load_ansur():
    rows = []
    for fname, sex in [("ANSUR_II_MALE_Public.csv", "male"),
                       ("ANSUR_II_FEMALE_Public.csv", "female")]:
        df = pd.read_csv(RAW / fname, encoding="latin-1")
        idcol = "subjectid" if "subjectid" in df.columns else "SubjectId"
        for _, d in df.iterrows():
            protocol = list(ANSUR_MAP.values()) + ["weight_kg", "age_years"]
            row = new_row("ansur2", "2010-2012", f"ansur2:{int(d[idcol])}", protocol)
            year = pd.to_datetime(d["Date"], errors="coerce")
            row.update(sex_recorded=sex, country_of_measurement="US",
                       athlete_status="military",
                       measurement_year=int(year.year) if pd.notna(year) else None,
                       circumference_method="tape_measured",
                       height_method="stadiometer", weight_method="scale_measured",
                       waist_site_code="umbilical_omphalion",
                       hip_site_code="max_buttock", chest_site_code="unknown",
                       neck_site_code="unknown", upper_arm_site_code="flexed_max",
                       thigh_site_code="unknown", calf_site_code="unknown",
                       protocol_version="ansur2_2010_2012",
                       ancestry_ethnicity_harmonised="unknown",
                       ancestry_ethnicity_source_code=(
                           f"DODRace={d['DODRace']};Ethnicity={d['Ethnicity']}"))
            if sex == "male":
                row.update(pregnancy_status="not_applicable",
                           menopausal_status="not_applicable",
                           breast_representation="not_applicable")
            set_val(row, "age_years", float(d["Age"]), "Age", "years")
            # weightkg is in tenths of a kilogram despite its name (verified:
            # mean 855.2 vs Weightlbs mean 188.0 lb = 85.3 kg).
            set_val(row, "weight_kg", float(d["weightkg"]) / 10.0,
                    "weightkg", "0.1kg", value_source=float(d["weightkg"]))
            for src, var in ANSUR_MAP.items():
                if pd.notna(d[src]):
                    set_val(row, var, float(d[src]) / 10.0, src, "mm",
                            value_source=float(d[src]))
            # every remaining measured dimension -> long store only
            for src in df.columns:
                if src in ANSUR_MAP or src in ANSUR_DEMO:
                    continue
                if pd.notna(d[src]) and isinstance(d[src], (int, float, np.floating)):
                    LONG_ROWS.append({
                        "record_id": row["record_id"], "dataset_id": "ansur2",
                        "dataset_cycle_wave": "2010-2012",
                        "record_kind": "individual",
                        "variable": "other_dimension_cm",
                        "value_canonical": float(d[src]) / 10.0,
                        "value_source": float(d[src]), "unit_source": "mm",
                        "status": 0, "source_variable_name": src,
                        "method_site_variant": None, "device_id": None,
                        "protocol_version": "ansur2_2010_2012",
                        "agg_sd": None, "agg_n": None, "dimension_code": src})
            for v in LABEL_VARS:
                set_status(row, v, 1)  # no labels in ANSUR II
            rows.append(row)
        print(f"ansur2 {fname}: {len(df)} rows")
    return rows


# ------------------------------------------------------------------ BodyM ---
BODYM_MAP = {
    "ankle": "ankle_circ_cm", "arm-length": "arm_length_cm",
    "bicep": "upper_arm_circ_cm", "calf": "calf_circ_cm",
    "chest": "chest_circ_cm", "forearm": "forearm_circ_cm",
    "hip": "hip_buttock_circ_cm", "leg-length": "leg_length_cm",
    "shoulder-breadth": "shoulder_breadth_cm",
    "shoulder-to-crotch": "trunk_length_cm", "thigh": "thigh_circ_cm",
    "waist": "waist_circ_cm", "wrist": "wrist_circ_cm",
}


def load_bodym():
    rows, seen = [], set()
    for split in ("train", "testA", "testB"):
        hwg = pd.read_csv(RAW / "bodym" / f"{split}_hwg_metadata.csv")
        meas = pd.read_csv(RAW / "bodym" / f"{split}_measurements.csv")
        df = hwg.merge(meas, on="subject_id", how="outer", indicator=True)
        for _, d in df.iterrows():
            sid = str(d["subject_id"])
            duplicate_id = sid in seen  # 1 ID occurs in testA+testB (flagged)
            seen.add(sid)
            protocol = list(BODYM_MAP.values()) + ["height_cm", "weight_kg"]
            row = new_row("bodym", split, f"bodym:{split}:{sid}", protocol)
            sex = d["gender"] if d["gender"] in ("male", "female") else "unknown"
            row.update(sex_recorded=sex, athlete_status="unknown",
                       circumference_method="scan_derived_3d",
                       height_method="unknown", weight_method="unknown",
                       waist_site_code="scan_derived_level_unknown",
                       hip_site_code="scan_derived_level_unknown",
                       chest_site_code="scan_derived_level_unknown",
                       upper_arm_site_code="scan_derived_level_unknown",
                       thigh_site_code="scan_derived_level_unknown",
                       calf_site_code="scan_derived_level_unknown",
                       protocol_version="bodym_3d_scan",
                       device_id="3d_scan_mesh",
                       ancestry_ethnicity_harmonised="unknown")
            if sex == "male":
                row.update(pregnancy_status="not_applicable",
                           menopausal_status="not_applicable",
                           breast_representation="not_applicable")
            set_status(row, "age_years", 1)  # no age released
            if pd.notna(d.get("height_cm")):
                set_val(row, "height_cm", float(d["height_cm"]), "height_cm", "cm")
            if pd.notna(d.get("weight_kg")):
                set_val(row, "weight_kg", float(d["weight_kg"]), "weight_kg", "kg")
            for src, var in BODYM_MAP.items():
                if pd.notna(d.get(src)):
                    set_val(row, var, float(d[src]), src, "cm",
                            method_variant="scan_derived_3d")
            if pd.notna(d.get("height")):  # scan-derived height, long only
                LONG_ROWS.append({
                    "record_id": row["record_id"], "dataset_id": "bodym",
                    "dataset_cycle_wave": split, "record_kind": "individual",
                    "variable": "other_dimension_cm",
                    "value_canonical": float(d["height"]),
                    "value_source": float(d["height"]), "unit_source": "cm",
                    "status": 0, "source_variable_name": "height",
                    "method_site_variant": "scan_derived_3d",
                    "device_id": "3d_scan_mesh",
                    "protocol_version": "bodym_3d_scan", "agg_sd": None,
                    "agg_n": None, "dimension_code": "bodym_scan_height_cm"})
            if duplicate_id:
                row["extra_qc_flag"] = "duplicate_subject_id_across_splits"
            for v in LABEL_VARS:
                set_status(row, v, 1)
            rows.append(row)
        print(f"bodym {split}: {len(df)} rows")
    return rows


# ---------------------------------------------------------------- StatLib ---
STATLIB_COLS = ["density", "bodyfat_siri_pct", "age", "weight_lb", "height_in",
                "neck", "chest", "abdomen", "hip", "thigh", "knee", "ankle",
                "biceps_extended", "forearm", "wrist"]
STATLIB_CIRC = {"neck": "neck_circ_cm", "chest": "chest_circ_cm",
                "abdomen": "abdomen_circ_cm", "hip": "hip_buttock_circ_cm",
                "thigh": "thigh_circ_cm", "knee": "knee_circ_cm",
                "ankle": "ankle_circ_cm", "biceps_extended": "upper_arm_circ_cm",
                "forearm": "forearm_circ_cm", "wrist": "wrist_circ_cm"}
# Johnson (1996) documented one-digit errors; raw values preserved, flagged.
STATLIB_QC = {42: "height_digit_error_suspected",
              48: "density_digit_error_suspected",
              76: "density_digit_error_suspected",
              96: "density_digit_error_suspected"}


def load_statlib():
    text = (RAW / "statlib_bodyfat.txt").read_text()
    data = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 15:
            try:
                data.append([float(p) for p in parts])
            except ValueError:
                pass
    df = pd.DataFrame(data, columns=STATLIB_COLS)
    assert len(df) == 252, len(df)
    rows = []
    for i, d in df.iterrows():
        case = i + 1
        protocol = list(STATLIB_CIRC.values()) + ["height_cm", "weight_kg",
                                                  "age_years"]
        row = new_row("statlib", "penrose1985", f"statlib:{case}", protocol)
        row.update(sex_recorded="male", country_of_measurement="US",
                   athlete_status="unknown", circumference_method="tape_measured",
                   height_method="unknown", weight_method="unknown",
                   waist_site_code="umbilical_omphalion",  # abdomen2 definition
                   hip_site_code="unknown", chest_site_code="unknown",
                   neck_site_code="unknown", upper_arm_site_code="unknown",
                   thigh_site_code="unknown",
                   protocol_version="behnke_wilmore_1974",
                   pregnancy_status="not_applicable",
                   menopausal_status="not_applicable",
                   breast_representation="not_applicable",
                   ancestry_ethnicity_harmonised="unknown",
                   label_method_bodyfat="hydrostatic_siri", label_tier_bodyfat=3,
                   extra_qc_flag=STATLIB_QC.get(case))
        set_val(row, "age_years", float(d["age"]), "age", "years")
        set_val(row, "weight_kg", float(d["weight_lb"]) * 0.45359237,
                "weight_lb", "lb", value_source=float(d["weight_lb"]))
        set_val(row, "height_cm", float(d["height_in"]) * 2.54,
                "height_in", "in", value_source=float(d["height_in"]))
        for src, var in STATLIB_CIRC.items():
            set_val(row, var, float(d[src]), src, "cm")
        set_val(row, "label_bodyfat_pct_incl_breast",
                float(d["bodyfat_siri_pct"]), "bodyfat_siri_pct", "pct")
        set_val(row, "label_body_density_g_ml", float(d["density"]),
                "density", "g/cm3")
        for v in LABEL_VARS:
            if row[f"{v}__status"] != 0:
                set_status(row, v, 1)
        rows.append(row)
    print(f"statlib: {len(rows)} rows")
    return rows


# ------------------------------------------------------------------ bdims ---
BDIMS_MAP = {
    "sho_gi": "shoulder_circ_cm", "che_gi": "chest_circ_cm",
    "wai_gi": "waist_circ_cm", "nav_gi": "abdomen_circ_cm",
    "hip_gi": "hip_buttock_circ_cm", "thi_gi": "thigh_circ_cm",
    "bic_gi": "upper_arm_circ_cm", "for_gi": "forearm_circ_cm",
    "kne_gi": "knee_circ_cm", "cal_gi": "calf_circ_cm",
    "ank_gi": "ankle_circ_cm", "wri_gi": "wrist_circ_cm",
    "bia_di": "shoulder_breadth_cm", "bii_di": "hip_breadth_cm",
    "che_de": "chest_depth_cm",
}
BDIMS_OTHER = ["bit_di", "che_di", "elb_di", "wri_di", "kne_di", "ank_di"]


def load_bdims():
    df = pd.read_csv(RAW / "bdims.csv")
    rows = []
    for i, d in df.iterrows():
        protocol = list(BDIMS_MAP.values()) + ["height_cm", "weight_kg", "age_years"]
        row = new_row("bdims", "heinz2003", f"bdims:{i + 1}", protocol)
        sex = "male" if d["sex"] == 1 else "female"  # 247 M / 260 F; height check
        row.update(sex_recorded=sex, athlete_status="unknown",
                   circumference_method="tape_measured",
                   height_method="unknown", weight_method="unknown",
                   waist_site_code="unknown", hip_site_code="unknown",
                   chest_site_code="unknown", upper_arm_site_code="unknown",
                   thigh_site_code="unknown", calf_site_code="unknown",
                   protocol_version="bdims_girth_diameter",
                   ancestry_ethnicity_harmonised="unknown")
        if sex == "male":
            row.update(pregnancy_status="not_applicable",
                       menopausal_status="not_applicable",
                       breast_representation="not_applicable")
        set_val(row, "age_years", float(d["age"]), "age", "years")
        set_val(row, "weight_kg", float(d["wgt"]), "wgt", "kg")
        set_val(row, "height_cm", float(d["hgt"]), "hgt", "cm")
        for src, var in BDIMS_MAP.items():
            set_val(row, var, float(d[src]), src, "cm")
        for src in BDIMS_OTHER:
            LONG_ROWS.append({
                "record_id": row["record_id"], "dataset_id": "bdims",
                "dataset_cycle_wave": "heinz2003", "record_kind": "individual",
                "variable": "other_dimension_cm",
                "value_canonical": float(d[src]), "value_source": float(d[src]),
                "unit_source": "cm", "status": 0, "source_variable_name": src,
                "method_site_variant": None, "device_id": None,
                "protocol_version": "bdims_girth_diameter", "agg_sd": None,
                "agg_n": None, "dimension_code": src})
        for v in LABEL_VARS:
            set_status(row, v, 1)
        rows.append(row)
    print(f"bdims: {len(rows)} rows")
    return rows


# --------------------------------------------------------------- NILS-LSA ---
NILS_MAP = {  # aggregates.csv variable -> schema variable (agg_variable)
    "height": "height_cm", "weight": "weight_kg",
    "body_mass_index": "bmi_kg_m2",
    "waist_circumference_at_midway": "waist_circ_cm",
    "waist_circumference_at_umbilicus": "abdomen_circ_cm",
    "ct_waist_circumference_umbilicus": "abdomen_circ_cm",
    "hip_circumference": "hip_buttock_circ_cm",
    "thigh_circumference_at_midway": "thigh_circ_cm",
    "thigh_circumference_at_10cm_above_knee": "thigh_circ_cm",
    "thigh_circumference_at_5cm_above_knee": "thigh_circ_cm",
    "calf_circumference": "calf_circ_cm",
    "upper_arm_circumference": "upper_arm_circ_cm",
    "sagittal_abdominal_diameter": "abdominal_depth_cm",
    "percent_body_fat": "label_bodyfat_pct_incl_breast",
    "total_fat_weight": "label_fat_mass_kg",
    "lean_body_weight": "label_lean_soft_tissue_kg",
    "trunk_fat_weight": "label_trunk_fat_mass_kg",
    "trunk_lean_weight": "label_trunk_lean_kg",
    "left_arm_fat_weight": "label_arm_fat_mass_kg",
    "right_arm_fat_weight": "label_arm_fat_mass_kg",
    "left_leg_fat_weight": "label_leg_fat_mass_kg",
    "right_leg_fat_weight": "label_leg_fat_mass_kg",
    "left_arm_lean_weight": "label_arm_lean_kg",
    "right_arm_lean_weight": "label_arm_lean_kg",
    "left_leg_lean_weight": "label_leg_lean_kg",
    "right_leg_lean_weight": "label_leg_lean_kg",
    "head_fat_weight": "label_head_fat_mass_kg",
    "ct_visceral_fat_area_umbilicus": "label_vat_area_cm2",
    "ct_subcutaneous_fat_area_umbilicus": "label_sat_area_cm2",
    "body_density": "label_body_density_g_ml",
    "subcutaneous_fat_thickness_right_of_umbilicus": "us_subcut_fat_abdomen_mm",
    "subcutaneous_fat_thickness_between_xiphoid_and_umbilicus": "us_subcut_fat_abdomen_mm",
    "subcutaneous_fat_thickness_upper_arm": "us_subcut_fat_upper_arm_mm",
    "subcutaneous_fat_thickness_anterior_upper_arm": "us_subcut_fat_upper_arm_mm",
    "subcutaneous_fat_thickness_thigh": "us_subcut_fat_thigh_mm",
    "subcutaneous_fat_thickness_posterior_mid_thigh": "us_subcut_fat_thigh_mm",
    "subcutaneous_fat_thickness_anterior_calf": "us_subcut_fat_calf_mm",
    "subcutaneous_fat_thickness_posterior_calf": "us_subcut_fat_calf_mm",
    "muscle_thickness_rectus_abdominis_at_right_of_umbilicus": "us_muscle_abdomen_mm",
    "muscle_thickness_triceps_brachii": "us_muscle_upper_arm_mm",
    "muscle_thickness_rectus_femoris_at_thigh": "us_muscle_thigh_mm",
    "muscle_thickness_gastrocnemius_and_soleus": "us_muscle_calf_mm",
}
NILS_WAVE_YEAR = {1: 1999, 2: 2001, 3: 2003, 4: 2005, 5: 2007, 6: 2009,
                  7: 2011, 8: 2015, 9: 2020}


def load_nils():
    agg = pd.read_csv(ROOT / "data" / "nils-lsa" / "aggregates.csv")
    # Exclude published marginals (sex=total and/or age_group=total):
    # they duplicate the sex x age cells (double counting).
    cells = agg[(agg.sex != "total") & (agg.age_group != "total")].copy()
    rows = []
    for _, d in cells.iterrows():
        var = NILS_MAP.get(d["variable"], "other_dimension_cm")
        rid = (f"nils_lsa:wave{int(d.wave)}:{d.sex}:{d.age_group}:"
               f"{d['variable']}:{d.method}")
        row = new_row("nils_lsa", f"wave{int(d.wave)}", rid)
        row["record_kind"] = "aggregate_cell"
        for v in STATUS_VARS:  # individual values not applicable to a cell
            row[f"{v}__status"] = 3
        row.update(sex_recorded=d.sex, country_of_measurement="JP",
                   athlete_status="general_population",
                   ancestry_ethnicity_harmonised="east_asian",
                   measurement_year=NILS_WAVE_YEAR[int(d.wave)],
                   age_band_lo_years=(float(d.age_min) if pd.notna(d.age_min) else None),
                   age_band_hi_years=(float(d.age_max) if pd.notna(d.age_max) else None),
                   agg_n=int(d.n), agg_variable=var, agg_mean=float(d["mean"]),
                   agg_sd=float(d.sd), agg_source_table=d.source_table_id,
                   extra_agg_source_variable=d["variable"],
                   extra_agg_method=d.method,
                   protocol_version=f"nils_lsa_wave{int(d.wave)}_{d.method}",
                   device_id={"dxa": "hologic_qdr4500a", "ct": "shimadzu_sct6800tx",
                              "ultrasound": "hitachi_echopal",
                              "bod_pod": "lmi_mab1000"}.get(d.method),
                   waist_site_code="midpoint_rib_iliac")
        if var == "label_bodyfat_pct_incl_breast":
            row["label_method_bodyfat"] = "dxa" if d.method == "dxa" else "air_displacement"
            row["label_tier_bodyfat"] = 2 if d.method == "dxa" else 3
        if var in ("label_vat_area_cm2", "label_sat_area_cm2"):
            row.update(label_method_vat="ct_single_slice", label_tier_vat=1,
                       vat_measurement_level="umbilical")
        LONG_ROWS.append({
            "record_id": rid, "dataset_id": "nils_lsa",
            "dataset_cycle_wave": f"wave{int(d.wave)}",
            "record_kind": "aggregate_cell", "variable": var,
            "value_canonical": float(d["mean"]), "value_source": float(d["mean"]),
            "unit_source": d.unit, "status": 0,
            "source_variable_name": d["variable"],
            "method_site_variant": d.method, "device_id": row["device_id"],
            "protocol_version": row["protocol_version"],
            "agg_sd": float(d.sd), "agg_n": int(d.n),
            "dimension_code": (d["variable"] if var == "other_dimension_cm" else None)})
        rows.append(row)
    print(f"nils_lsa: {len(rows)} aggregate cells "
          f"(of {len(agg)} published rows; marginals excluded)")
    return rows


# ---------------------------------------------------------------- KNHANES ---
# Extension point (rows NOT included: not acquired, registration required).
# When Yosuke supplies data/knhanes/raw/ (SAS .sas7bdat + user guides):
#   1. add pyreadstat via `uv add pyreadstat`;
#   2. fill KNHANES_MAP from each year's raw-data user guide (DXA variable
#      names are deliberately not guessed here);
#   3. implement load_knhanes() mirroring load_nhanes(): dataset_id='knhanes',
#      country KR, waist_site_code='midpoint_rib_iliac', DXA tier 2,
#      no VAT/SAT (structural), age top-code 80, survey_weight=wt_itvex;
#   4. append its rows in main(). Schema, status codes, masks, summaries
#      and LODO split keys already accept knhanes rows unchanged.
KNHANES_MAP = {  # anchors verified in data/knhanes/INVENTORY.md only
    "HE_wc": "waist_circ_cm", "HE_BMI": "bmi_kg_m2",
    "sex": "sex_recorded", "age": "age_years", "wt_itvex": "survey_weight",
    # height/weight/DXA names: to fill from user guide after download
}


def load_knhanes(raw_dir=None):
    raise NotImplementedError(
        "KNHANES not acquired (registration + pledge by Yosuke required); "
        "see KNHANES_MAP / README extension point.")


# --------------------------------------------------------- derived features ---
def _obs(row, var):
    return row.get(var) is not None and row.get(f"{var}__status") == 0


def _shell(row, site, circ_var, pinch_var, us_var):
    """Shell core/area/fraction for one site; pinch preferred, else US."""
    if not _obs(row, circ_var) or row[circ_var] <= 0:
        row[f"shell_input_family_{site}"] = "none"
        return
    C = row[circ_var]
    if pinch_var and _obs(row, pinch_var):
        s = row[pinch_var] / 10.0  # mm -> cm, double layer
        core = C - math.pi * CONFIG["shell_pinch_alpha"] * s
        area = C * s / 2 - math.pi * s ** 2 / 4
        family = "pinch"
    elif us_var and _obs(row, us_var):
        t = row[us_var] / 10.0  # single layer
        core = C - 2 * math.pi * t
        area = C * t - math.pi * t ** 2
        family = "ultrasound"
    else:
        row[f"shell_input_family_{site}"] = "none"
        return
    if core <= 0 or area < 0:  # implausible: flag, never clip silently
        for suffix in ("core_circ", "area", "fraction"):
            var = (f"shell_{suffix}_{site}_cm" if suffix == "core_circ"
                   else f"shell_{suffix}_{site}_cm2" if suffix == "area"
                   else f"shell_fraction_{site}")
            set_status(row, var, 6)
        row[f"shell_input_family_{site}"] = family
        return
    set_val(row, f"shell_core_circ_{site}_cm", core, f"derived:{circ_var}+thickness")
    set_val(row, f"shell_area_{site}_cm2", area, f"derived:{circ_var}+thickness")
    set_val(row, f"shell_fraction_{site}", area / (C ** 2 / (4 * math.pi)),
            f"derived:{circ_var}+thickness")
    row[f"shell_input_family_{site}"] = family


def _cylinder_volume(circ, length):
    return circ ** 2 / (4 * math.pi) * length


def _frustum_volume(c1, c2, length):
    a1, a2 = c1 ** 2 / (4 * math.pi), c2 ** 2 / (4 * math.pi)
    return length / 3 * (a1 + a2 + math.sqrt(a1 * a2))


def derive(row):
    if row["record_kind"] != "individual":
        return row
    sex, age = row["sex_recorded"], row["age_years"]
    row["extra_adult_primary_flag"] = (
        None if age is None else bool(age >= CONFIG["adult_primary_min_age"]))
    # breast / menopause applicability
    if sex == "male":
        for v in ("bust_top_circ_cm", "underbust_circ_cm", "bust_diff_cm",
                  "breast_volume_est_ml", "breast_mass_est_kg",
                  "breast_fat_mass_est_kg"):
            if v in STATUS_VARS:
                set_status(row, v, 3)
    # indices from observed inputs only
    if _obs(row, "weight_kg") and _obs(row, "height_cm") and row["height_cm"] > 0:
        set_val(row, "bmi_kg_m2", row["weight_kg"] / (row["height_cm"] / 100) ** 2,
                "derived:weight/height^2")
    if (_obs(row, "waist_circ_cm") and _obs(row, "height_cm")
            and row["height_cm"] > 0 and row["waist_circ_cm"] > 0):
        set_val(row, "waist_height_ratio", row["waist_circ_cm"] / row["height_cm"],
                "derived:waist/height")
        if sex in ("male", "female"):
            set_val(row, "relative_fat_mass_pct",
                    64 - 20 * (row["height_cm"] / row["waist_circ_cm"])
                    + (12 if sex == "female" else 0), "derived:rfm")
    if (_obs(row, "waist_circ_cm") and _obs(row, "hip_buttock_circ_cm")
            and row["hip_buttock_circ_cm"] > 0):
        set_val(row, "waist_hip_ratio",
                row["waist_circ_cm"] / row["hip_buttock_circ_cm"],
                "derived:waist/hip")
    skin = [v for v in STATUS_VARS if v.startswith("skinfold_")
            and v.endswith("_mm") and _obs(row, v)]
    if skin:
        set_val(row, "skinfold_sum_mm", sum(row[v] for v in skin),
                "derived:skinfold_sum")
        row["extra_skinfold_site_set"] = "+".join(
            v.replace("skinfold_", "").replace("_mm", "") for v in skin)
    # navy / deurenberg: coefficients owned by T10, not materialised in T11
    # shell features (waist uses subscapular pinch as documented proxy, U-14)
    _shell(row, "upper_arm", "upper_arm_circ_cm", "skinfold_triceps_mm",
           "us_subcut_fat_upper_arm_mm")
    _shell(row, "waist", "waist_circ_cm",
           "skinfold_abdominal_mm" if _obs(row, "skinfold_abdominal_mm")
           else "skinfold_subscapular_mm", "us_subcut_fat_abdomen_mm")
    _shell(row, "thigh", "thigh_circ_cm", "skinfold_thigh_mm",
           "us_subcut_fat_thigh_mm")
    _shell(row, "calf", "calf_circ_cm", "skinfold_calf_mm",
           "us_subcut_fat_calf_mm")
    _shell(row, "forearm", "forearm_circ_cm", None, None)
    shell_sites = [s for s in ("upper_arm", "waist", "thigh", "calf", "forearm")
                   if _obs(row, f"shell_area_{s}_cm2")]
    if shell_sites:
        set_val(row, "shell_total_area_cm2",
                sum(row[f"shell_area_{s}_cm2"] for s in shell_sites),
                "derived:shell_area_sum")
        row["extra_shell_site_set"] = "+".join(shell_sites)
    if _obs(row, "shell_area_upper_arm_cm2"):
        set_val(row, "arm_fat_area_cm2", row["shell_area_upper_arm_cm2"],
                "derived:frisancho_alias")
        set_val(row, "corrected_arm_muscle_circ_cm",
                row["shell_core_circ_upper_arm_cm"], "derived:alias_no_bone_corr")
    # segment volumes: measured lengths only (no height proportions, U-13)
    shell_volumes = []  # (volume, side multiplier)
    if _obs(row, "upper_arm_circ_cm") and _obs(row, "upper_arm_length_cm"):
        L = row["upper_arm_length_cm"]
        set_val(row, "segment_volume_upper_arm_cm3",
                _cylinder_volume(row["upper_arm_circ_cm"], L),
                "derived:cylinder_upper_arm")
        if _obs(row, "shell_core_circ_upper_arm_cm"):
            sv = (_cylinder_volume(row["upper_arm_circ_cm"], L)
                  - _cylinder_volume(row["shell_core_circ_upper_arm_cm"], L))
            set_val(row, "segment_shell_volume_upper_arm_cm3", sv,
                    "derived:shell_cylinder_upper_arm")
            shell_volumes.append((sv, 2))
    if _obs(row, "thigh_circ_cm") and _obs(row, "thigh_length_cm"):
        L = row["thigh_length_cm"]
        set_val(row, "segment_volume_thigh_cm3",
                _cylinder_volume(row["thigh_circ_cm"], L), "derived:cylinder_thigh")
        if _obs(row, "shell_core_circ_thigh_cm"):
            sv = (_cylinder_volume(row["thigh_circ_cm"], L)
                  - _cylinder_volume(row["shell_core_circ_thigh_cm"], L))
            set_val(row, "segment_shell_volume_thigh_cm3", sv,
                    "derived:shell_cylinder_thigh")
            shell_volumes.append((sv, 2))
    if _obs(row, "calf_circ_cm") and _obs(row, "shank_length_cm"):
        L = row["shank_length_cm"]
        set_val(row, "segment_volume_calf_cm3",
                _cylinder_volume(row["calf_circ_cm"], L), "derived:cylinder_calf")
        if _obs(row, "shell_core_circ_calf_cm"):
            sv = (_cylinder_volume(row["calf_circ_cm"], L)
                  - _cylinder_volume(row["shell_core_circ_calf_cm"], L))
            set_val(row, "segment_shell_volume_calf_cm3", sv,
                    "derived:shell_cylinder_calf")
            shell_volumes.append((sv, 2))
    if (_obs(row, "waist_circ_cm") and _obs(row, "hip_buttock_circ_cm")
            and _obs(row, "trunk_length_cm")):
        L = row["trunk_length_cm"]
        set_val(row, "segment_volume_trunk_cm3",
                _frustum_volume(row["waist_circ_cm"], row["hip_buttock_circ_cm"], L),
                "derived:frustum_waist_hip")
        if _obs(row, "shell_core_circ_waist_cm"):
            # hip core unknown: shrink hip by same shell thickness as waist
            shrink = row["waist_circ_cm"] - row["shell_core_circ_waist_cm"]
            sv = (_frustum_volume(row["waist_circ_cm"], row["hip_buttock_circ_cm"], L)
                  - _frustum_volume(row["shell_core_circ_waist_cm"],
                                    row["hip_buttock_circ_cm"] - shrink, L))
            set_val(row, "segment_shell_volume_trunk_cm3", sv,
                    "derived:shell_frustum_waist_hip_proxy")
            shell_volumes.append((sv, 1))
    if shell_volumes:
        set_val(row, "shell_mass_est_kg",
                CONFIG["shell_fat_density_g_cm3"]
                * sum(v * m for v, m in shell_volumes) / 1000,
                "derived:shell_mass_0.90g_ml")
    row["segment_length_source"] = (
        "measured" if any(_obs(row, v) for v in
                          ("upper_arm_length_cm", "thigh_length_cm",
                           "shank_length_cm", "trunk_length_cm")) else "none")
    # ---- constructed / derived labels (observed inputs only)
    if _obs(row, "label_arm_lean_kg") and _obs(row, "label_leg_lean_kg"):
        set_val(row, "label_appendicular_lean_kg",
                row["label_arm_lean_kg"] + row["label_leg_lean_kg"],
                "derived:arm+leg_lean")
    if (_obs(row, "label_trunk_fat_mass_kg") and _obs(row, "label_fat_mass_kg")
            and row["label_fat_mass_kg"] > 0):
        set_val(row, "label_trunk_fat_pct_of_total_fat",
                100 * row["label_trunk_fat_mass_kg"] / row["label_fat_mass_kg"],
                "derived:trunk_fat/total_fat")
    if _obs(row, "label_vat_area_cm2") and _obs(row, "label_sat_area_cm2"):
        vat, sat = row["label_vat_area_cm2"], row["label_sat_area_cm2"]
        if vat + sat > 0:
            set_val(row, "label_vat_share_abdominal_fat_pct",
                    100 * vat / (vat + sat), "derived:vat/(vat+sat)_area")
            row["vat_share_basis"] = "area"
        if sat > 0:
            set_val(row, "label_vat_sat_area_ratio", vat / sat,
                    "derived:vat/sat_area")
    if (_obs(row, "label_vat_mass_kg") and _obs(row, "weight_kg")
            and row["weight_kg"] > 0):
        set_val(row, "label_vat_mass_pct_body_mass",
                100 * row["label_vat_mass_kg"] / row["weight_kg"],
                "derived:vat_mass/weight")
    # breast-excluded BF%: denominator weight - breast mass; men unchanged.
    # No pooled source measures breast mass, so female rows stay status 7.
    if sex == "male" and _obs(row, "label_bodyfat_pct_incl_breast"):
        set_val(row, "label_bodyfat_pct_excl_breast",
                row["label_bodyfat_pct_incl_breast"],
                "derived:men_unchanged_identity")
    elif sex == "female":
        set_status(row, "label_bodyfat_pct_excl_breast", 7)
    # label tiers for rows whose tier was not set by the loader
    if row["label_tier_bodyfat"] is None and any(
            _obs(row, v) for v in ("label_bodyfat_pct_incl_breast",
                                   "label_trunk_fat_pct_of_trunk",
                                   "label_fat_mass_kg",
                                   "label_lean_soft_tissue_kg")):
        # NHANES DXA family (tier 2) even when total BF% itself is missing
        row["label_tier_bodyfat"] = 2
        row["label_method_bodyfat"] = row["label_method_bodyfat"] or "dxa"
    # masks: generated from status + tier policy, never hand-edited
    max_tier = CONFIG["label_mask_max_tier"]
    tb, tv = row["label_tier_bodyfat"], row["label_tier_vat"]
    row["mask_label_bodyfat_pct_incl_breast"] = bool(
        _obs(row, "label_bodyfat_pct_incl_breast") and tb is not None and tb <= max_tier)
    row["mask_label_bodyfat_pct_excl_breast"] = bool(
        _obs(row, "label_bodyfat_pct_excl_breast") and tb is not None and tb <= max_tier)
    row["mask_label_trunk_fat"] = bool(
        _obs(row, "label_trunk_fat_pct_of_trunk") and tb is not None and tb <= max_tier)
    row["mask_label_vat"] = bool(
        _obs(row, "label_vat_area_cm2") and tv is not None and tv <= max_tier)
    row["mask_label_sat"] = bool(
        _obs(row, "label_sat_area_cm2") and tv is not None and tv <= max_tier)
    row["mask_label_lean_mass"] = bool(
        _obs(row, "label_lean_soft_tissue_kg") and tb is not None and tb <= max_tier)
    return row


# ------------------------------------------------------------------ summary ---
SUMMARY_LABELS = [
    "label_bodyfat_pct_incl_breast", "label_bodyfat_pct_excl_breast",
    "label_trunk_fat_pct_of_trunk", "extra_android_fat_pct",
    "label_vat_area_cm2", "label_sat_area_cm2", "label_fat_mass_kg",
    "label_lean_soft_tissue_kg", "label_appendicular_lean_kg",
    "label_body_density_g_ml",
]
PANEL_VARS = ["height_cm", "weight_kg", "waist_circ_cm", "hip_buttock_circ_cm",
              "upper_arm_circ_cm", "thigh_circ_cm", "calf_circ_cm",
              "chest_circ_cm", "neck_circ_cm", "skinfold_triceps_mm",
              "skinfold_subscapular_mm", "label_bodyfat_pct_incl_breast",
              "label_vat_area_cm2"]


def summaries(wide):
    ind = wide[wide.record_kind == "individual"]
    adult = ind[ind.extra_adult_primary_flag == True]  # noqa: E712
    rows = []
    for ds, sub in ind.groupby("dataset_id"):
        sub_a = adult[adult.dataset_id == ds]
        rec = {"dataset_id": ds, "rows_individual": len(sub),
               "rows_adult_primary": len(sub_a),
               "rows_male": int((sub.sex_recorded == "male").sum()),
               "rows_female": int((sub.sex_recorded == "female").sum())}
        for lab in SUMMARY_LABELS:
            rec[f"n_adult_{lab}"] = int((sub_a[f"{lab}__status"] == 0).sum())
            rec[f"n_all_{lab}"] = int((sub[f"{lab}__status"] == 0).sum())
        rows.append(rec)
    label_n = pd.DataFrame(rows).sort_values("dataset_id")
    label_n.to_csv(POOLED / "summary_label_n.csv", index=False)

    # missingness patterns over the core panel (adult individual rows)
    pat = adult.copy()
    bits = [(pat[f"{v}__status"] == 0).astype(int).astype(str)
            for v in PANEL_VARS]
    pat["pattern"] = bits[0].str.cat(bits[1:])
    patterns = (pat.groupby(["dataset_id", "pattern"]).size()
                .rename("n_adult_rows").reset_index()
                .sort_values(["dataset_id", "n_adult_rows"],
                             ascending=[True, False]))
    patterns["panel_vars"] = ",".join(PANEL_VARS)
    patterns.to_csv(POOLED / "missingness_patterns.csv", index=False)

    status_rows = []
    for ds, sub in ind.groupby("dataset_id"):
        for v in STATUS_VARS:
            vc = sub[f"{v}__status"].value_counts()
            for code, n in vc.items():
                status_rows.append({"dataset_id": ds, "variable": v,
                                    "status": int(code), "n_rows": int(n)})
    pd.DataFrame(status_rows).to_csv(POOLED / "status_counts.csv", index=False)
    return label_n, patterns


def validate(wide):
    """Reconcile with Wave 1 measured counts (examined adults, NHANES)."""
    nh = wide[(wide.dataset_id == "nhanes")
              & (wide.extra_adult_primary_flag == True)]  # noqa: E712
    checks = {
        "nhanes_adult_bodyfat_pct": (
            int((nh.label_bodyfat_pct_incl_breast__status == 0).sum()), 26090),
        "nhanes_adult_trunk_fat_pct": (
            int((nh.label_trunk_fat_pct_of_trunk__status == 0).sum()), 28069),
        "nhanes_adult_android_fat_pct": (
            int((nh.extra_android_fat_pct__status == 0).sum()), 20536),
        "nhanes_adult_vat_area": (
            int((nh.label_vat_area_cm2__status == 0).sum()), 12977),
        "nhanes_adult_sat_area": (
            int((nh.label_sat_area_cm2__status == 0).sum()), 12977),
    }
    early = nh[nh.dataset_cycle_wave.isin(EARLY_CYCLES)]
    panel = ["waist_circ_cm", "upper_arm_circ_cm", "thigh_circ_cm",
             "calf_circ_cm", "skinfold_triceps_mm", "skinfold_subscapular_mm",
             "height_cm", "weight_kg", "label_bodyfat_pct_incl_breast"]
    full = early[np.logical_and.reduce(
        [early[f"{v}__status"] == 0 for v in panel])]
    checks["nhanes_early_full_panel"] = (len(full), 11561)
    ok = True
    for name, (got, want) in checks.items():
        print(f"validate {name}: got {got}, Wave1 {want}, "
              f"{'OK' if got == want else 'DEVIATION'}")
        ok &= got == want
    # invariants: value non-null iff status 0 (schema vars)
    for v in STATUS_VARS:
        bad = wide[(wide[f"{v}__status"] == 0) != wide[v].notna()]
        # aggregate rows: agg_mean carries the value, individual col is null
        bad = bad[bad.record_kind == "individual"]
        if len(bad):
            print(f"invariant violation {v}: {len(bad)} rows")
            ok = False
    print("validate overall:", "OK" if ok else "FAILED")
    return checks, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true",
                    help="sequentially download missing raw files first")
    args = ap.parse_args()
    if args.download:
        download_missing()
    write_download_manifest()
    rows = []
    rows += load_nhanes()
    rows += load_ansur()
    rows += load_bodym()
    rows += load_statlib()
    rows += load_bdims()
    # NILS-LSA aggregates omitted in CI build (not labelled training rows)
    # rows += load_nils()
    # KNHANES: not acquired -> no rows (extension point above).
    rows = [derive(r) for r in rows]
    wide = pd.DataFrame(rows)
    ordered = (SCHEMA_VARS + [f"{v}__status" for v in STATUS_VARS] + EXTRA_VARS)
    wide = wide.reindex(columns=ordered)
    # stable dtypes for parquet
    for v in STATUS_VARS:
        wide[f"{v}__status"] = wide[f"{v}__status"].astype("int8")
    for v in SCHEMA_VARS:
        if SCHEMA_TYPE[v] == "float":
            wide[v] = pd.to_numeric(wide[v], errors="coerce").astype("float64")
    wide.to_parquet(POOLED / "pooled_wide.parquet", index=False)
    long_df = pd.DataFrame(LONG_ROWS)
    long_df.to_parquet(POOLED / "pooled_long.parquet", index=False)
    print(f"wide: {wide.shape}, long: {long_df.shape}")
    print(wide.groupby(["dataset_id", "record_kind"]).size().to_string())
    label_n, patterns = summaries(wide)
    print(label_n.to_string(index=False))
    checks, ok = validate(wide)
    (POOLED / "build_config.json").write_text(json.dumps(
        {"config": CONFIG, "validation": {k: list(v) for k, v in checks.items()},
         "validation_ok": bool(ok)}, indent=2))
    if not ok:
        raise SystemExit("validation failed; see deviations above")


if __name__ == "__main__":
    main()
