"""LightGBM modification layer (unit P6) for the body-fat estimator.

Custom objectives, monotonicity/interaction constraint builders, and
classical initial-score plumbing. This package contains no training code,
never imports LightGBM, and never fits a model; future training code
consumes these pieces. See README.md.
"""

from .constraints import (
    MONOTONE_ROLES,
    FeatureRole,
    build_constraint_params,
    build_interaction_constraints,
    build_monotone_constraints,
    validate_constraint_params,
    validate_interaction_constraints,
    validate_monotone_constraints,
)
from .initial_score import (
    check_init_score_space,
    combine_prediction,
    dataset_kwargs,
    init_score_from_classical_estimate,
    init_score_summary,
    residual_target,
    validate_init_score,
)
from .objectives import (
    AsymmetricSquaredLoss,
    LogTargetSquaredLoss,
    QuantileLoss,
    exact_pinball_loss,
)

__all__ = [
    "MONOTONE_ROLES",
    "AsymmetricSquaredLoss",
    "FeatureRole",
    "LogTargetSquaredLoss",
    "QuantileLoss",
    "build_constraint_params",
    "build_interaction_constraints",
    "build_monotone_constraints",
    "check_init_score_space",
    "combine_prediction",
    "dataset_kwargs",
    "exact_pinball_loss",
    "init_score_from_classical_estimate",
    "init_score_summary",
    "residual_target",
    "validate_constraint_params",
    "validate_init_score",
    "validate_interaction_constraints",
    "validate_monotone_constraints",
]
