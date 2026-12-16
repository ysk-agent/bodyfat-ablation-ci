"""Pure candidate feature transforms for the body-fat estimator (N4).

Six canonical families from
``research/feature-engineering/task-units.md``: ``shape_ratio``,
``geometric_volume``, ``density_proxy``, ``skinfold_transform``,
``classical_formula``, ``age_transform``. No model connection, no
training, no I/O, no imputation. See README.md for conventions, the
name->formula table, and unconfirmed items pending reconciliation
with unit N3.
"""

from .common import FeatureSpec
from .registry import (
    FAMILIES,
    FEATURES,
    FEATURES_BY_NAME,
    compute_features,
    features_by_family,
)

__all__ = [
    "FAMILIES",
    "FEATURES",
    "FEATURES_BY_NAME",
    "FeatureSpec",
    "compute_features",
    "features_by_family",
]
