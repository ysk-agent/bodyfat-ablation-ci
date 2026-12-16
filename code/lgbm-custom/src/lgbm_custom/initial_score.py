"""Classical-estimate initial-score plumbing for residual boosting.

Idea (``research/model-decisions.md``, modification layer 3): a classical
estimate such as RFM or a shell-model estimate forms the base prediction and
boosting learns only the correction. Two equivalent wirings exist; pick one,
never both (using both double-counts the classical estimate):

Mode A -- ``init_score`` (preferred)
    ``lightgbm.Dataset(X, label=y, init_score=init_score_from_classical_estimate(est))``
    with the label in original units and a log-target objective. LightGBM's
    raw score starts at the classical estimate (in log space) and each tree
    adds a correction. At prediction time the same classical estimate must be
    supplied again as ``init_score`` for the new rows -- the booster does not
    store it (``init_score`` is not saved in the model file), so the training
    artefact set must record which classical estimator produced it.

Mode B -- residual label
    Train on ``residual_target(y, init_score)`` with no ``init_score``, and
    predict with ``combine_prediction(tree_score, init_score)``. Equivalent
    to Mode A for losses that depend on ``y_pred - target`` (all three
    objectives in this package), but easier to wire up wrongly at prediction
    time, so Mode A is preferred.

Space discipline is the main failure mode: with a log-target objective the
initial score must be ``log(classical percent)``, not the percent itself.
``check_init_score_space`` guards the pairing, and every helper here takes
an explicit ``space`` argument (``"log"`` or ``"raw"``) rather than guessing.
"""

from __future__ import annotations

import numpy as np

from ._validation import as_1d_float_array

_SPACES = ("log", "raw")


def _check_space(space: str) -> str:
    if space not in _SPACES:
        raise ValueError(f"space must be one of {_SPACES}, got {space!r}")
    return space


def validate_init_score(
    init_score,
    n_samples: int | None = None,
    *,
    allow_scalar: bool = False,
) -> np.ndarray:
    """Validate an initial-score array; return it as float64 1-D (a copy).

    Rejects NaN/inf, empty input, 2-D input (including ``(n, 1)``), and --
    when ``n_samples`` is given -- any length mismatch. A scalar constant
    initial score is accepted only with ``allow_scalar=True`` and a known
    ``n_samples`` to broadcast to.
    """
    arr = np.asarray(init_score)
    if arr.ndim == 0:
        if not allow_scalar:
            raise ValueError(
                "init_score is a scalar; pass allow_scalar=True with n_samples "
                "if a constant initial score is intended"
            )
        if n_samples is None:
            raise ValueError("allow_scalar=True requires n_samples to broadcast to")
        value = float(arr) if arr.dtype != bool else float("nan")
        if not np.isfinite(value):
            raise ValueError(f"scalar init_score must be finite, got {init_score!r}")
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        return np.full(n_samples, value, dtype=np.float64)
    validated = as_1d_float_array(init_score, "init_score")
    if n_samples is not None and validated.shape[0] != n_samples:
        raise ValueError(
            f"init_score has length {validated.shape[0]}, expected {n_samples}"
        )
    return validated


def init_score_from_classical_estimate(
    estimate_pct,
    *,
    space: str = "log",
    floor: float | None = None,
    n_samples: int | None = None,
) -> np.ndarray:
    """Initial score from a classical body-fat estimate in percent.

    ``space="log"`` (for log-target objectives) returns ``log(estimate)`` and
    requires a positive estimate unless ``floor`` opts into flooring;
    ``space="raw"`` returns the estimate unchanged (validated copy).
    """
    _check_space(space)
    estimate = as_1d_float_array(estimate_pct, "estimate_pct")
    if n_samples is not None and estimate.shape[0] != n_samples:
        raise ValueError(
            f"estimate_pct has length {estimate.shape[0]}, expected {n_samples}"
        )
    if floor is not None and not (np.isfinite(floor) and floor > 0):
        raise ValueError(f"floor must be a positive finite number or None, got {floor!r}")
    if space == "raw":
        if floor is not None:
            raise ValueError("floor only applies with space='log'")
        return estimate
    if floor is None:
        if np.any(estimate <= 0):
            raise ValueError(
                "classical estimate must be > 0 for a log-space init_score; "
                "fix the estimator output or pass an explicit floor=..."
            )
        return np.log(estimate)
    return np.log(np.maximum(estimate, floor))


def residual_target(
    y_true_pct,
    init_score,
    *,
    space: str = "log",
    floor: float | None = None,
) -> np.ndarray:
    """Residual label for Mode B: target (in ``space``) minus ``init_score``.

    ``y_true_pct`` is in percent; ``init_score`` must already be in
    ``space`` (see ``init_score_from_classical_estimate``). Do not combine
    this with a Dataset ``init_score`` -- that double-counts the classical
    estimate.
    """
    _check_space(space)
    y_true = as_1d_float_array(y_true_pct, "y_true_pct")
    init = validate_init_score(init_score, n_samples=y_true.shape[0])
    if space == "raw":
        if floor is not None:
            raise ValueError("floor only applies with space='log'")
        return y_true - init
    if floor is not None and not (np.isfinite(floor) and floor > 0):
        raise ValueError(f"floor must be a positive finite number or None, got {floor!r}")
    if floor is None:
        if np.any(y_true <= 0):
            raise ValueError(
                "log-space residual target requires y_true_pct > 0; exclude "
                "non-positive labels or pass an explicit floor=..."
            )
        return np.log(y_true) - init
    return np.log(np.maximum(y_true, floor)) - init


def combine_prediction(
    tree_raw_score,
    init_score,
    *,
    space: str = "log",
    exponentiate: bool = True,
) -> np.ndarray:
    """Final prediction from tree correction plus initial score.

    ``tree_raw_score`` is the booster's raw output *without* an initial
    score applied (Mode B, or Mode A prediction where the caller adds the
    init score manually). With ``space="log"`` and ``exponentiate=True``
    (default) the result is in percent; with ``exponentiate=False`` it stays
    in log space. ``space="raw"`` requires ``exponentiate=False``.
    """
    _check_space(space)
    tree = as_1d_float_array(tree_raw_score, "tree_raw_score")
    init = validate_init_score(init_score, n_samples=tree.shape[0])
    total = init + tree
    if space == "raw":
        if exponentiate:
            raise ValueError("exponentiate=True only applies with space='log'")
        return total
    return np.exp(total) if exponentiate else total


def check_init_score_space(objective, space: str) -> None:
    """Raise if ``space`` does not match the objective's raw-score space.

    Duck-typed on the objective's ``log_target`` attribute, so it works with
    the objectives in this package without importing them here.
    """
    _check_space(space)
    log_target = getattr(objective, "log_target", None)
    if log_target is None:
        raise ValueError(
            f"objective {objective!r} has no log_target attribute; "
            "cannot check init_score space"
        )
    expected = "log" if log_target else "raw"
    if space != expected:
        raise ValueError(
            f"init_score space {space!r} does not match objective "
            f"{type(objective).__name__} (raw score is in {expected!r} space); "
            "a percent-scale init_score with a log objective (or vice versa) "
            "would start boosting from a nonsensical base"
        )


def dataset_kwargs(init_score, n_samples: int | None = None) -> dict:
    """Validated ``{"init_score": array}`` fragment for ``lightgbm.Dataset``."""
    return {"init_score": validate_init_score(init_score, n_samples=n_samples)}


def init_score_summary(init_score) -> dict:
    """Small sanity summary (n/min/max/mean) for logs and artefact records."""
    validated = validate_init_score(init_score)
    return {
        "n": int(validated.shape[0]),
        "min": float(validated.min()),
        "max": float(validated.max()),
        "mean": float(validated.mean()),
    }
