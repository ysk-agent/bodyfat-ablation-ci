"""Gradient-boosting family: one HistGradientBoosting model per head.

Choice and justification: scikit-learn's HistGradientBoostingRegressor is
used over LightGBM/XGBoost because (a) it handles NaN natively by learning a
default direction per split, which is the missing-panel mechanism this
project needs; (b) it supports quantile loss for interval heads and
sample weights for label-quality tiers in the same estimator; (c) it adds no
dependency beyond scikit-learn, keeping the uv environment reproducible on
this VM. LightGBM would be a drop-in replacement behind this interface if
T15 shows a speed/accuracy need; the feature matrix contract would not
change.

Missingness states are collapsed to NaN here (schema section 4 permits this
inside a model that cannot use the distinction); the NN family is the one
that distinguishes structural / measured-missing / not-applicable tokens.
Site/method codes remain categorical inputs, so e.g. waist site is visible.

Masked-panel augmentation is materialised: the training matrix is the
original rows plus ``gbm_n_aug_copies`` independently masked copies, with
labels and weights repeated (weights divided by copies+1). Each head trains
only on rows carrying that label (partial-label masking).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .base import BaseModel
from .calibration import CalibrationTerms
from .config import ModelConfig
from .contract import (PreparedData, build_feature_spec, learn_country_vocab,
                       prepare, transform_y)
from .masking import augment_panel


def feature_matrix(prepared: PreparedData) -> tuple[np.ndarray, list[str]]:
    """Numeric values (NaN = missing) + one-hot categoricals.

    A missing categorical yields NaN across its whole one-hot block, so the
    native missing branch sees "not measured", distinct from any category.
    An unseen category yields all zeros (known-absent for every known level).
    """
    blocks = [prepared.numeric]
    names = list(prepared.spec.numeric_vars)
    for j, var in enumerate(prepared.spec.cat_vars):
        vocab = prepared.spec.cat_vocab[var]
        width = len(vocab) + 1  # last column: unseen category
        block = np.zeros((prepared.n, width))
        codes = prepared.cat_code[:, j]
        observed = codes >= 0
        block[observed, codes[observed]] = 1.0
        block[~observed, :] = np.nan
        blocks.append(block)
        names.extend([f"{var}={v}" for v in vocab] + [f"{var}=__unseen__"])
    return np.hstack(blocks), names


class GBMModel(BaseModel):
    family = "gbm"

    def __init__(self, config: ModelConfig | None = None):
        super().__init__(config or ModelConfig())
        self.models: dict[str, dict[str, HistGradientBoostingRegressor]] = {}
        self.feature_names: list[str] = []

    def _estimator(self, loss: str, alpha: float | None = None):
        kwargs = dict(
            max_iter=self.config.gbm_max_iter,
            learning_rate=self.config.gbm_learning_rate,
            max_leaf_nodes=self.config.gbm_max_leaf_nodes,
            min_samples_leaf=self.config.gbm_min_samples_leaf,
            l2_regularization=self.config.gbm_l2_regularization,
            max_bins=self.config.gbm_max_bins,
            early_stopping=False,  # augmented copies would leak across folds
            random_state=self.config.seed,
        )
        if loss == "quantile":
            return HistGradientBoostingRegressor(loss="quantile",
                                                 quantile=alpha, **kwargs)
        return HistGradientBoostingRegressor(loss="squared_error", **kwargs)

    def fit(self, df: pd.DataFrame) -> "GBMModel":
        rng = np.random.default_rng(self.config.seed)
        self.spec = build_feature_spec(self.config, learn_country_vocab(df))
        prepared = prepare(df, self.spec, self.config)

        copies = [prepared] + [augment_panel(prepared, self.config, rng)
                               for _ in range(self.config.gbm_n_aug_copies)]
        matrices = [feature_matrix(c)[0] for c in copies]
        _, self.feature_names = feature_matrix(prepared)
        X_aug = np.vstack(matrices)
        n_copies = len(copies)

        head_report = {}
        for head in self.config.head_specs():
            mask = prepared.label_mask[head.name]
            y_t = transform_y(head, prepared.labels[head.name])
            if mask.sum() < self.config.gbm_min_head_rows:
                head_report[head.name] = {
                    "n_label_rows": int(mask.sum()), "trained": False,
                    "reason": f"below gbm_min_head_rows="
                              f"{self.config.gbm_min_head_rows}"}
                continue
            mask_aug = np.tile(mask, n_copies)
            y_aug = np.tile(y_t, n_copies)[mask_aug]
            w_aug = np.tile(prepared.label_weight[head.name],
                            n_copies)[mask_aug] / n_copies
            X_head = X_aug[mask_aug]
            lo_alpha, hi_alpha = self.config.quantile_alphas
            fitted = {
                "point": self._estimator("squared_error").fit(X_head, y_aug,
                                                              sample_weight=w_aug),
                "q_lo": self._estimator("quantile", lo_alpha).fit(
                    X_head, y_aug, sample_weight=w_aug),
                "q_hi": self._estimator("quantile", hi_alpha).fit(
                    X_head, y_aug, sample_weight=w_aug),
            }
            self.models[head.name] = fitted
            head_report[head.name] = {
                "n_label_rows": int(mask.sum()),
                "n_training_rows_augmented": int(mask_aug.sum()),
                "trained": True,
            }

        self.calibration = CalibrationTerms(
            shrinkage_k=self.config.calibration_shrinkage_k,
            residual_source="in_sample")
        self._fit_calibration(prepared)
        self.report = {
            "family": self.family,
            "n_rows": prepared.n,
            "n_row_trainable": int(prepared.row_trainable.sum()),
            "n_aug_copies": self.config.gbm_n_aug_copies,
            "n_features": len(self.feature_names),
            "heads": head_report,
            "calibration": self.calibration.summary(),
            "contract_issues": prepared.issues,
            "config": self.config.to_dict(),
        }
        return self

    def _fit_calibration(self, prepared: PreparedData) -> None:
        raw = self._predict_transformed(prepared)
        for head in self.config.head_specs():
            if head.name not in raw:
                continue
            mask = prepared.label_mask[head.name]
            if mask.sum() == 0:
                continue
            y_t = transform_y(head, prepared.labels[head.name])
            residuals = y_t[mask] - raw[head.name][0][mask]
            self.calibration.fit_head(
                head.name, residuals, prepared.calibration_key[mask],
                prepared.label_weight[head.name][mask])

    def refit_calibration(self, df: pd.DataFrame,
                          residual_source: str = "holdout") -> None:
        """Refit calibration intercepts from an honest (OOF/holdout) frame."""
        prepared = prepare(df, self.spec, self.config)
        self.calibration = CalibrationTerms(
            shrinkage_k=self.config.calibration_shrinkage_k,
            residual_source=residual_source)
        self._fit_calibration(prepared)
        self.report["calibration"] = self.calibration.summary()

    def _predict_transformed(self, prepared: PreparedData) -> dict:
        X, _ = feature_matrix(prepared)
        out = {}
        for name, fitted in self.models.items():
            out[name] = (fitted["point"].predict(X),
                         fitted["q_lo"].predict(X),
                         fitted["q_hi"].predict(X))
        return out
