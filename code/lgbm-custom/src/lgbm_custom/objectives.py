"""Custom LightGBM objectives: grad/hess for three regression losses.

Conventions (read before wiring into training)
-----------------------------------------------
* ``y_pred`` is always the **raw score** LightGBM is optimising. For a
  log-target objective the raw score lives in log space; the corresponding
  body-fat percentage is ``exp(y_pred)`` (see ``inverse_prediction``).
* ``y_true`` is always in **original units** (body-fat percent). Objectives
  with ``log_target=True`` (and ``LogTargetSquaredLoss``) transform it
  internally with ``log(y_true)``. Do not pre-transform the label for those
  objectives, and do not pass a log label to a non-log objective.
* Sample weights multiply the per-sample loss, gradient, and Hessian exactly
  once, inside this module. Both adapters (``sklearn_objective`` and
  ``train_objective``) forward the dataset weight here; the caller must not
  additionally scale grad/hess by hand. Note that LightGBM's scikit-learn
  wrapper decides whether to pass the weight by counting the callable's
  parameters, so the sklearn adapter deliberately has exactly three
  parameters ``(y_true, y_pred, weight)`` -- a two-parameter callable would
  silently drop the weights.
* ``loss`` returns the **per-sample** (weighted) loss vector, which is what
  the finite-difference gradient tests differentiate. ``mean_loss`` is the
  weighted mean, for reporting.

Losses
------
1. ``LogTargetSquaredLoss`` -- ``0.5 * (y_pred - log(y_true))**2``.
2. ``AsymmetricSquaredLoss`` -- ``0.5 * a * r**2`` with ``r = y_pred - target``
   and ``a = over_weight`` when over-predicting (``r > 0``), else
   ``under_weight``. Optionally in log space.
3. ``QuantileLoss`` -- smoothed pinball (check) loss for quantile ``tau``.
   The exact pinball loss is piecewise linear: its Hessian is zero almost
   everywhere, which gives LightGBM no curvature for leaf values or split
   gains. This implementation therefore uses the smooth surrogate

       L(r) = tau * r + eps * softplus(-r / eps),   r = target - y_pred,

   whose slope tends to ``tau`` for ``r >> eps`` and to ``tau - 1`` for
   ``r << -eps`` (the exact pinball slopes), and whose Hessian
   ``sigmoid(-r/eps) * (1 - sigmoid(-r/eps)) / eps`` is a bump of height
   ``1 / (4 * eps)`` centred at ``r = 0``. ``eps`` (``smoothing``) is in
   raw-score units: log points for a log target, percentage points
   otherwise. ``exact_pinball_loss`` is provided for evaluation only.

A non-positive label under a log target raises by default. The single
0.0% body-fat label noted in ``research/feature-engineering/
feature-candidates.md`` must be excluded or explicitly floored by the
caller; passing ``floor=...`` opts into ``log(max(y_true, floor))`` and
accepts the resulting bias for floored rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._validation import as_1d_float_array, validate_sample_weight


def _check_floor(floor: float | None) -> None:
    if floor is not None and not (np.isfinite(floor) and floor > 0):
        raise ValueError(f"floor must be a positive finite number or None, got {floor!r}")


def _log_target(y_true: np.ndarray, floor: float | None) -> np.ndarray:
    if floor is None:
        if np.any(y_true <= 0):
            raise ValueError(
                "log target requires y_true > 0; exclude non-positive labels "
                "or pass an explicit floor=... to opt into flooring"
            )
        return np.log(y_true)
    return np.log(np.maximum(y_true, floor))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # tanh form is overflow-safe for large |x|.
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class _Objective:
    """Base class: adapters and shared plumbing. Subclasses define the loss."""

    log_target: bool = False
    floor: float | None = None

    # -- subclass hooks ----------------------------------------------------
    def _target(self, y_true: np.ndarray) -> np.ndarray:
        """Target in raw-score space."""
        if self.log_target:
            return _log_target(y_true, self.floor)
        return y_true

    def _loss_unweighted(self, target: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _grad_hess_unweighted(
        self, target: np.ndarray, y_pred: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    # -- public API --------------------------------------------------------
    def _prepare(self, y_true, y_pred, sample_weight):
        y_true_arr = as_1d_float_array(y_true, "y_true")
        y_pred_arr = as_1d_float_array(y_pred, "y_pred")
        if y_true_arr.shape != y_pred_arr.shape:
            raise ValueError(
                f"y_true and y_pred must have the same shape, got "
                f"{y_true_arr.shape} and {y_pred_arr.shape}"
            )
        weight = validate_sample_weight(sample_weight, y_true_arr.shape[0])
        return self._target(y_true_arr), y_pred_arr, weight

    def loss(self, y_true, y_pred, sample_weight=None) -> np.ndarray:
        """Per-sample weighted loss vector."""
        target, pred, weight = self._prepare(y_true, y_pred, sample_weight)
        return weight * self._loss_unweighted(target, pred)

    def mean_loss(self, y_true, y_pred, sample_weight=None) -> float:
        """Weighted mean loss (sum of weighted losses / sum of weights)."""
        target, pred, weight = self._prepare(y_true, y_pred, sample_weight)
        total_weight = float(weight.sum())
        if total_weight <= 0:
            raise ValueError("mean_loss is undefined when all sample weights are zero")
        return float(np.dot(weight, self._loss_unweighted(target, pred)) / total_weight)

    def grad_hess(self, y_true, y_pred, sample_weight=None) -> tuple[np.ndarray, np.ndarray]:
        """Gradient and Hessian of the per-sample loss w.r.t. ``y_pred``."""
        target, pred, weight = self._prepare(y_true, y_pred, sample_weight)
        grad, hess = self._grad_hess_unweighted(target, pred)
        return weight * grad, weight * hess

    def __call__(self, y_true, y_pred, sample_weight=None) -> tuple[np.ndarray, np.ndarray]:
        """LightGBM scikit-learn-API signature: ``(y_true, y_pred, weight)``.

        Exactly three parameters (besides ``self``) so LightGBM's wrapper
        forwards the sample weight instead of dropping it.
        """
        return self.grad_hess(y_true, y_pred, sample_weight)

    def sklearn_objective(self):
        """Return a plain 3-parameter callable for the sklearn API objective parameter."""
        objective = self

        def func(y_true, y_pred, weight):
            return objective.grad_hess(y_true, y_pred, weight)

        func.__name__ = f"{type(self).__name__}_sklearn_objective"
        return func

    def train_objective(self):
        """Return an ``fobj(preds, dataset)`` callable for ``lightgbm.train``.

        Duck-typed on ``dataset.get_label()`` / ``dataset.get_weight()`` so
        this package never imports LightGBM. The dataset weight is applied
        here, once; LightGBM does not apply it again for a custom objective.
        """
        objective = self

        def fobj(preds, dataset):
            labels = dataset.get_label()
            weight = dataset.get_weight() if hasattr(dataset, "get_weight") else None
            return objective.grad_hess(labels, preds, weight)

        fobj.__name__ = f"{type(self).__name__}_train_objective"
        return fobj

    def transform_target(self, y_true) -> np.ndarray:
        """Label in raw-score space (``log(y_true)`` for log objectives)."""
        return self._target(as_1d_float_array(y_true, "y_true"))

    def inverse_prediction(self, y_pred) -> np.ndarray:
        """Raw score back to original units (``exp`` for log objectives)."""
        pred = as_1d_float_array(y_pred, "y_pred")
        return np.exp(pred) if self.log_target else pred


@dataclass(frozen=True)
class LogTargetSquaredLoss(_Objective):
    """Squared loss on log body-fat: ``0.5 * (y_pred - log(y_true))**2``.

    ``y_pred`` is in log space; ``y_true`` is in percent and must be > 0
    unless ``floor`` is given.
    """

    floor: float | None = None
    log_target = True

    def __post_init__(self) -> None:
        _check_floor(self.floor)

    def _loss_unweighted(self, target, y_pred):
        return 0.5 * (y_pred - target) ** 2

    def _grad_hess_unweighted(self, target, y_pred):
        return y_pred - target, np.ones_like(y_pred)


@dataclass(frozen=True)
class AsymmetricSquaredLoss(_Objective):
    """Squared loss with different weights for over- vs under-prediction.

    ``r = y_pred - target``; loss ``0.5 * over_weight * r**2`` for ``r > 0``
    and ``0.5 * under_weight * r**2`` for ``r <= 0``. The gradient is
    continuous; the Hessian steps between the two weights at ``r = 0``
    (the value at exactly ``r = 0`` is ``under_weight``). With
    ``log_target=True`` the residual is in log space, so the asymmetry is
    multiplicative in percent terms.
    """

    over_weight: float = 1.0
    under_weight: float = 1.0
    log_target: bool = False
    floor: float | None = None

    def __post_init__(self) -> None:
        for name, value in (("over_weight", self.over_weight), ("under_weight", self.under_weight)):
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value!r}")
        _check_floor(self.floor)
        if self.floor is not None and not self.log_target:
            raise ValueError("floor only applies with log_target=True")

    def _coefficient(self, residual: np.ndarray) -> np.ndarray:
        return np.where(residual > 0, self.over_weight, self.under_weight)

    def _loss_unweighted(self, target, y_pred):
        residual = y_pred - target
        return 0.5 * self._coefficient(residual) * residual**2

    def _grad_hess_unweighted(self, target, y_pred):
        residual = y_pred - target
        coefficient = self._coefficient(residual)
        return coefficient * residual, coefficient


@dataclass(frozen=True)
class QuantileLoss(_Objective):
    """Smoothed pinball loss for quantile ``tau`` (see module docstring).

    ``smoothing`` (eps) is in raw-score units and must be > 0. Smaller eps
    tracks the exact pinball loss more closely but concentrates the Hessian
    into a taller, narrower bump (peak ``1 / (4 * eps)``); rows far from
    the quantile then have near-zero Hessian, so future training should pair
    this with a sane ``min_sum_hessian_in_leaf`` / ``lambda_l2``.
    ``hess_floor`` optionally adds a constant to the Hessian as a Newton
    stabiliser; with ``hess_floor > 0`` the Hessian is deliberately no
    longer the exact second derivative of ``loss``.
    """

    tau: float = 0.5
    smoothing: float = 0.01
    log_target: bool = False
    floor: float | None = None
    hess_floor: float = 0.0

    def __post_init__(self) -> None:
        if not (np.isfinite(self.tau) and 0.0 < self.tau < 1.0):
            raise ValueError(f"tau must be in (0, 1), got {self.tau!r}")
        if not (np.isfinite(self.smoothing) and self.smoothing > 0):
            raise ValueError(f"smoothing must be positive and finite, got {self.smoothing!r}")
        if not (np.isfinite(self.hess_floor) and self.hess_floor >= 0):
            raise ValueError(f"hess_floor must be >= 0 and finite, got {self.hess_floor!r}")
        _check_floor(self.floor)
        if self.floor is not None and not self.log_target:
            raise ValueError("floor only applies with log_target=True")

    def _loss_unweighted(self, target, y_pred):
        residual = target - y_pred  # positive = under-prediction
        eps = self.smoothing
        # eps * softplus(-r/eps), computed stably via logaddexp.
        return self.tau * residual + eps * np.logaddexp(0.0, -residual / eps)

    def _grad_hess_unweighted(self, target, y_pred):
        residual = target - y_pred
        eps = self.smoothing
        s = _sigmoid(-residual / eps)
        # dL/dy_pred = -(tau - s); d2L/dy_pred2 = s(1-s)/eps.
        grad = s - self.tau
        hess = s * (1.0 - s) / eps + self.hess_floor
        return grad, hess


def exact_pinball_loss(y_true, y_pred, tau: float, sample_weight=None) -> np.ndarray:
    """Per-sample exact (unsmoothed) pinball loss, for evaluation only.

    Both arguments are in the same space (transform first if evaluating a
    log-space quantile). Not usable as a LightGBM objective: its Hessian is
    zero almost everywhere.
    """
    if not (np.isfinite(tau) and 0.0 < tau < 1.0):
        raise ValueError(f"tau must be in (0, 1), got {tau!r}")
    y_true_arr = as_1d_float_array(y_true, "y_true")
    y_pred_arr = as_1d_float_array(y_pred, "y_pred")
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, got "
            f"{y_true_arr.shape} and {y_pred_arr.shape}"
        )
    weight = validate_sample_weight(sample_weight, y_true_arr.shape[0])
    residual = y_true_arr - y_pred_arr
    return weight * np.where(residual >= 0, tau * residual, (tau - 1.0) * residual)
