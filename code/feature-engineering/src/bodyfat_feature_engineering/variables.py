"""Source-variable vocabulary, taken from ``contract.py`` NUMERIC_GROUPS.

Short site names are used inside feature names; the mapping to the exact
contract variable is kept here so feature names stay joinable.

Bust variables (``bust_top_circ_cm``, ``underbust_circ_cm``) are
deliberately excluded: the breast model is kept separate and bust
features are not integrated into body-fat training (task-units.md).
"""

from __future__ import annotations

# short site -> contract circumference variable (cm)
CIRCUMFERENCES: dict[str, str] = {
    "neck": "neck_circ_cm",
    "shoulder": "shoulder_circ_cm",
    "chest": "chest_circ_cm",
    "waist": "waist_circ_cm",
    "abdomen": "abdomen_circ_cm",
    "hip": "hip_buttock_circ_cm",
    "upper_arm": "upper_arm_circ_cm",
    "forearm": "forearm_circ_cm",
    "wrist": "wrist_circ_cm",
    "thigh": "thigh_circ_cm",
    "knee": "knee_circ_cm",
    "calf": "calf_circ_cm",
    "ankle": "ankle_circ_cm",
    "head": "head_circ_cm",
}

# Canonical pairwise ratios (task-units.md shape_ratio): (numerator, denominator)
PAIRWISE_RATIOS: tuple[tuple[str, str], ...] = (
    ("waist", "hip"),
    ("waist", "upper_arm"),  # "waist/arm"
    ("waist", "thigh"),
    ("upper_arm", "thigh"),  # "arm/thigh"
    ("calf", "thigh"),
    ("neck", "waist"),
    ("chest", "waist"),
)

# short site -> contract skinfold variable (mm)
SKINFOLDS: dict[str, str] = {
    "triceps": "skinfold_triceps_mm",
    "biceps": "skinfold_biceps_mm",
    "subscapular": "skinfold_subscapular_mm",
    "suprailiac": "skinfold_suprailiac_mm",
    "abdominal": "skinfold_abdominal_mm",
    "thigh": "skinfold_thigh_mm",
    "calf": "skinfold_calf_mm",
    "chest_pectoral": "skinfold_chest_pectoral_mm",
    "midaxillary": "skinfold_midaxillary_mm",
}

TRUNK_SKINFOLDS: tuple[str, ...] = (
    "subscapular",
    "suprailiac",
    "abdominal",
    "chest_pectoral",
    "midaxillary",
)
LIMB_SKINFOLDS: tuple[str, ...] = ("triceps", "biceps", "thigh", "calf")

# Skinfold site -> corresponding circumference site, for
# skinfold/circumference ratios. Trunk-site correspondences
# (subscapular->chest, suprailiac->waist, chest_pectoral/midaxillary
# ->chest) are provisional and listed as unconfirmed in the README.
SKINFOLD_CIRCUMFERENCE: dict[str, str] = {
    "triceps": "upper_arm",
    "biceps": "upper_arm",
    "subscapular": "chest",
    "suprailiac": "waist",
    "abdominal": "abdomen",
    "thigh": "thigh",
    "calf": "calf",
    "chest_pectoral": "chest",
    "midaxillary": "chest",
}

# Shell (pinch) sites: circumference site -> skinfold site.
# Waist uses the abdominal pinch as proxy (schema.md section 10.3 calls
# the trunk shell the weakest shell feature). Forearm has a derived_shell
# slot in contract.py but no pinch site, so it is not a pinch shell site.
SHELL_SITES: dict[str, str] = {
    "upper_arm": "triceps",
    "waist": "abdominal",
    "thigh": "thigh",
    "calf": "calf",
}

HEIGHT = "height_cm"
WEIGHT = "weight_kg"
AGE = "age_years"
SEX = "sex_recorded"
