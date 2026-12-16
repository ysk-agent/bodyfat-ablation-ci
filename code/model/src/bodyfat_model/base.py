"""Shared prediction-frame assembly for both model families."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .config import HeadSpec, ModelConfig
from .contract import PreparedData, inverse_y
from .uncertainty import Z90, widen_interval


class BaseModel:
    family = "base"

    def __init__(self, config: ModelConfig):
        self.config = config
        self.spec = None
        self.calibration = None
        self.report: dict = {}

    # Subclasses return, per head, transformed-scale (point, q_lo, q_hi)
    # arrays, or None for a head that could not be trained.
    def _predict_transformed(self, prepared: PreparedData) -> dict:
        raise NotImplementedError

    def predict_prepared(self, prepared: PreparedData,
                         apply_calibration: bool | None = None) -> pd.DataFrame:
        if apply_calibration is None:
            apply_calibration = self.config.apply_calibration_at_inference
        raw = self._predict_transformed(prepared)
        out = pd.DataFrame(index=range(prepared.n))
        if prepared.record_id is not None:
            out["record_id"] = prepared.record_id
        age = prepared.age_years
        out["age_flag"] = np.where(
            np.isnan(age), "age_unknown",
            np.where(age < self.config.minor_age_years, "minor", "adult"))
        out["n_observed_numeric"] = np.sum(~np.isnan(prepared.numeric), axis=1)
        out["n_observed_categorical"] = np.sum(prepared.cat_code >= 0, axis=1)

        for head in self.config.head_specs():
            pred = raw.get(head.name)
            if pred is None:
                for suffix in ("pred", "sigma", "q10", "q90"):
                    out[f"{head.name}_{suffix}"] = np.nan
                continue
            point_t, lo_t, hi_t = (np.asarray(a, dtype=float) for a in pred)
            lo_t, hi_t = np.minimum(lo_t, hi_t), np.maximum(lo_t, hi_t)
            if self.calibration is not None:
                if apply_calibration:
                    b = self.calibration.intercept_for(
                        head.name, prepared.calibration_key)
                    point_t, lo_t, hi_t = point_t + b, lo_t + b, hi_t + b
                else:
                    # New population: b = 0, tau widens the interval.
                    lo_t, hi_t = widen_interval(
                        point_t, lo_t, hi_t, self.calibration.tau(head.name))
            sigma_t = (hi_t - lo_t) / (2 * Z90)
            point = np.clip(inverse_y(head, point_t), head.clip_lo, head.clip_hi)
            lo = np.clip(inverse_y(head, lo_t), head.clip_lo, head.clip_hi)
            hi = np.clip(inverse_y(head, hi_t), head.clip_lo, head.clip_hi)
            # Sigma on the original scale (exact for identity; symmetric
            # delta approximation for log1p heads).
            sigma = (np.clip(inverse_y(head, point_t + sigma_t),
                             head.clip_lo, head.clip_hi)
                     - np.clip(inverse_y(head, point_t - sigma_t),
                               head.clip_lo, head.clip_hi)) / 2
            out[f"{head.name}_pred"] = point
            out[f"{head.name}_sigma"] = sigma
            out[f"{head.name}_q10"] = lo
            out[f"{head.name}_q90"] = hi

        # Derived display quantity (visceral-definition.md sec. 6): slice
        # VAT share from the two area heads, never an independent head.
        if {"vat_area_cm2_pred", "sat_area_cm2_pred"} <= set(out.columns):
            vat, sat = out["vat_area_cm2_pred"], out["sat_area_cm2_pred"]
            out["vat_share_l45_pct_pred"] = 100 * vat / (vat + sat)
        return out

    def predict(self, df: pd.DataFrame,
                apply_calibration: bool | None = None) -> pd.DataFrame:
        from .contract import prepare  # local to avoid cycle at import time
        prepared = prepare(df, self.spec, self.config)
        return self.predict_prepared(prepared, apply_calibration)

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path) -> "BaseModel":
        with open(path, "rb") as fh:
            return pickle.load(fh)  # noqa: S301 - own model files only
