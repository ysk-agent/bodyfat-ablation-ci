"""Feature registry: every candidate feature, grouped by canonical family.

The registry is the single source of truth for feature names, formulas,
units, and source variables; the README name->formula table is generated
from it for reconciliation with unit N3. ``compute_features`` is a pure
row mapping -> feature dict transform: no model connection, no I/O, no
imputation. Rows must already contain status-0 values only (see
``common.py``); absent keys are missing.
"""

from __future__ import annotations

from typing import Mapping

from . import (
    age_transform,
    classical_formula,
    density_proxy,
    geometric_volume,
    shape_ratio,
    skinfold_transform,
)
from .common import FeatureSpec, Row, Value

FAMILIES: tuple[str, ...] = (
    "shape_ratio",
    "geometric_volume",
    "density_proxy",
    "skinfold_transform",
    "classical_formula",
    "age_transform",
)

FEATURES: tuple[FeatureSpec, ...] = (
    shape_ratio.FEATURES
    + geometric_volume.FEATURES
    + density_proxy.FEATURES
    + skinfold_transform.FEATURES
    + classical_formula.FEATURES
    + age_transform.FEATURES
)

FEATURES_BY_NAME: dict[str, FeatureSpec] = {spec.name: spec for spec in FEATURES}

if len(FEATURES_BY_NAME) != len(FEATURES):  # pragma: no cover - import guard
    raise AssertionError("duplicate feature names in registry")


def compute_features(row: Row) -> dict[str, Value]:
    """Compute every candidate feature for one row of source variables.

    Keys are contract.py variable names (``height_cm``, ``waist_circ_cm``,
    ``skinfold_triceps_mm``, ``age_years``, ``sex_recorded``, ...).
    Returns ``{feature_name: float | None}`` for all registered
    features, in registry order. Extra keys are ignored.
    """
    return {spec.name: spec.compute(row) for spec in FEATURES}


def features_by_family() -> dict[str, tuple[FeatureSpec, ...]]:
    """Registry grouped by canonical family name, in family order."""
    return {
        family: tuple(spec for spec in FEATURES if spec.family == family)
        for family in FAMILIES
    }


def markdown_table() -> str:
    """Name -> formula table (Markdown) generated from the registry."""
    lines = [
        "| Feature | Family | Formula | Unit | Source variables |",
        "|---|---|---|---|---|",
    ]
    for spec in FEATURES:
        formula = spec.formula.replace("|", "\\|")
        sources = ", ".join(f"`{source}`" for source in spec.sources)
        lines.append(
            f"| `{spec.name}` | {spec.family} | {formula} | {spec.unit} "
            f"| {sources} |"
        )
    return "\n".join(lines) + "\n"
