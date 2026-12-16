"""Uncertainty outputs and calibration hooks for T13.

Both families emit, per head: point prediction, sigma (original scale), and
q10/q90. GBM quantiles come from quantile-loss heads; NN quantiles from its
Gaussian variance head. These helpers evaluate whether the emitted intervals
mean what they claim; T13 builds its protocol on them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

Z90 = 1.2815515655446004  # standard-normal 90th percentile


def interval_coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict:
    """Empirical coverage and width of [lo, hi] intervals (nominal 80%)."""
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if ok.sum() == 0:
        return {"n": 0, "coverage": float("nan"), "mean_width": float("nan"),
                "below_frac": float("nan"), "above_frac": float("nan")}
    y, lo, hi = y[ok], lo[ok], hi[ok]
    return {
        "n": int(ok.sum()),
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
        "mean_width": float(np.mean(hi - lo)),
        "below_frac": float(np.mean(y < lo)),
        "above_frac": float(np.mean(y > hi)),
    }


def interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                   alpha: float = 0.2) -> float:
    """Winkler interval score at level 1-alpha (lower is better)."""
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if ok.sum() == 0:
        return float("nan")
    y, lo, hi = y[ok], lo[ok], hi[ok]
    score = (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) \
        + (2 / alpha) * np.maximum(y - hi, 0)
    return float(np.mean(score))


def sigma_calibration(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
                      n_bins: int = 5) -> pd.DataFrame:
    """Bin by predicted sigma; compare mean sigma with realised RMSE.

    A calibrated sigma has rmse / mean_sigma near 1 in every bin. This is
    the hook T13 uses per subgroup (sex / age / body-fat band / panel).
    """
    ok = np.isfinite(y) & np.isfinite(mu) & np.isfinite(sigma) & (sigma > 0)
    if ok.sum() < n_bins:
        return pd.DataFrame(columns=["bin", "n", "mean_sigma", "rmse", "ratio"])
    y, mu, sigma = y[ok], mu[ok], sigma[ok]
    edges = np.quantile(sigma, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    bin_id = np.digitize(sigma, edges[1:-1])
    rows = []
    for b in range(n_bins):
        sel = bin_id == b
        if sel.sum() == 0:
            continue
        rmse = float(np.sqrt(np.mean((y[sel] - mu[sel]) ** 2)))
        mean_sigma = float(np.mean(sigma[sel]))
        rows.append({"bin": b, "n": int(sel.sum()), "mean_sigma": mean_sigma,
                     "rmse": rmse, "ratio": rmse / mean_sigma})
    return pd.DataFrame(rows)


def widen_interval(point_t: np.ndarray, lo_t: np.ndarray, hi_t: np.ndarray,
                   extra_sigma_t: float) -> tuple[np.ndarray, np.ndarray]:
    """Widen transformed-scale interval by an independent sigma (quadrature).

    Used to add calibration-term (population-shift) variance tau to the
    model's own interval while preserving its asymmetry.
    """
    if extra_sigma_t <= 0:
        return lo_t, hi_t
    add = Z90 * extra_sigma_t
    lo = point_t - np.sqrt(np.maximum(point_t - lo_t, 0) ** 2 + add ** 2)
    hi = point_t + np.sqrt(np.maximum(hi_t - point_t, 0) ** 2 + add ** 2)
    return lo, hi
