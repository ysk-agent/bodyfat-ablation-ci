"""Dataset calibration terms: shrunk per-source intercepts (schema sec. 5).

Prediction form:  y = f(inputs, population covariates) + b[calibration group]
where b is fitted on training residuals only. Dataset/cycle/device/protocol
identity enters exclusively through b; it is never a feature of f. At
inference on a new person b = 0 (prior mean) and the fitted between-group
variance tau^2 is added to the predictive uncertainty, which is exactly the
population-shift uncertainty leave-one-dataset-out evaluation estimates.

Residuals used here should ideally be out-of-fold or holdout residuals;
in-sample residuals underestimate both b and tau. ``fit`` therefore takes
residuals as an argument so T13/T15 can supply honest ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CalibrationTerms:
    """Per-head intercept by calibration group, in transformed label scale."""

    intercepts: dict[str, dict[str, float]] = field(default_factory=dict)
    tau2: dict[str, float] = field(default_factory=dict)  # between-group var
    group_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    shrinkage_k: float = 50.0
    residual_source: str = "in_sample"

    def fit_head(self, head: str, residuals: np.ndarray, keys: np.ndarray,
                 weights: np.ndarray) -> None:
        """Shrunk intercept b_g = sum(w r) / (sum(w) + k) per group."""
        intercepts: dict[str, float] = {}
        counts: dict[str, int] = {}
        for key in np.unique(keys):
            sel = keys == key
            w, r = weights[sel], residuals[sel]
            intercepts[str(key)] = float(np.sum(w * r) / (np.sum(w) + self.shrinkage_k))
            counts[str(key)] = int(sel.sum())
        self.intercepts[head] = intercepts
        self.group_counts[head] = counts
        if len(intercepts) > 1:
            vals = np.array(list(intercepts.values()))
            wts = np.array([counts[k] for k in intercepts], dtype=float)
            mean = np.average(vals, weights=wts)
            self.tau2[head] = float(np.average((vals - mean) ** 2, weights=wts))
        else:
            self.tau2[head] = 0.0

    def intercept_for(self, head: str, keys: np.ndarray) -> np.ndarray:
        table = self.intercepts.get(head, {})
        return np.array([table.get(str(k), 0.0) for k in keys], dtype=float)

    def tau(self, head: str) -> float:
        return float(np.sqrt(self.tau2.get(head, 0.0)))

    def summary(self) -> dict:
        return {
            "shrinkage_k": self.shrinkage_k,
            "residual_source": self.residual_source,
            "tau_by_head": {h: self.tau(h) for h in self.tau2},
            "intercepts": self.intercepts,
            "group_counts": self.group_counts,
        }
