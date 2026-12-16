"""Missing-token neural net family (NumPy implementation).

Architecture: every input variable becomes one token.

* Numeric variable, observed: ``base_emb[var] + z * value_emb[var]`` where
  ``z`` is the standardised value.
* Numeric variable, missing: a learned missing token
  ``miss_emb[var, state]`` distinguishing structural (1), measured-missing
  (2), not-applicable (3), and other missing states (5/6/7/9/10) where the
  status columns provide them (schema section 4).
* Categorical variable, observed: embedding of the category (unseen category
  gets its own learned token); missing: per-variable missing token as above.

Tokens are pooled as concat[mean, sum/sqrt(T)] and fed to an MLP trunk with
per-head Gaussian outputs (mu, log-variance). Training loss is the
partial-label, tier-weighted Gaussian NLL: each head contributes only on
rows carrying that label. Masked-panel augmentation is applied per batch
(row-wise template draws), so the same person is seen under many panels.

Why NumPy rather than PyTorch: the model is small (tokens x 8 dims, MLP
128/64), the VM environment stays light and reproducible under uv, and the
manual backprop is gradient-checked in the test suite. The interface
(fit/predict/report) is framework-shaped so a PyTorch port for T14
pretraining can replace the internals without touching callers; T14's
reconstruction pretraining can initialise the token embeddings exposed via
``embedding_state()`` / ``load_embedding_state()``.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .base import BaseModel
from .calibration import CalibrationTerms
from .config import ModelConfig
from .contract import (PreparedData, build_feature_spec, learn_country_vocab,
                       prepare, status_bucket, transform_y)
from .masking import augment_rows
from .uncertainty import Z90

LOGVAR_MIN, LOGVAR_MAX = -6.0, 4.0


def _slice(prepared: PreparedData, idx: np.ndarray) -> PreparedData:
    return PreparedData(
        spec=prepared.spec,
        numeric=prepared.numeric[idx],
        numeric_status=prepared.numeric_status[idx],
        cat_code=prepared.cat_code[idx],
        cat_status=prepared.cat_status[idx],
        labels={k: v[idx] for k, v in prepared.labels.items()},
        label_mask={k: v[idx] for k, v in prepared.label_mask.items()},
        label_weight={k: v[idx] for k, v in prepared.label_weight.items()},
        calibration_key=prepared.calibration_key[idx],
        row_trainable=prepared.row_trainable[idx],
        age_years=prepared.age_years[idx],
        record_id=None if prepared.record_id is None else prepared.record_id[idx],
        issues=[],
    )


def _tree_map(fn, *trees):
    if isinstance(trees[0], dict):
        return {k: _tree_map(fn, *[t[k] for t in trees]) for k in trees[0]}
    if isinstance(trees[0], list):
        return [_tree_map(fn, *[t[i] for t in trees])
                for i in range(len(trees[0]))]
    return fn(*trees)


class MissingTokenNN(BaseModel):
    family = "nn"

    def __init__(self, config: ModelConfig | None = None):
        super().__init__(config or ModelConfig())
        self.params: dict | None = None
        self.numeric_mean: np.ndarray | None = None
        self.numeric_std: np.ndarray | None = None
        self.label_mean: dict[str, float] = {}
        self.label_std: dict[str, float] = {}
        self.trained_heads: set[str] = set()

    # -- parameter initialisation -------------------------------------------
    def _init_params(self, rng: np.random.Generator) -> dict:
        d = self.config.nn_embedding_dim
        h1, h2 = self.config.nn_hidden_dims
        n_num = len(self.spec.numeric_vars)
        n_cat = len(self.spec.cat_vars)
        n_heads = len(self.config.heads)

        def emb(*shape):
            return rng.normal(0, 0.1, size=shape)

        def dense(fan_in, fan_out):
            return rng.normal(0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))

        return {
            "num_base": emb(n_num, d),
            "num_val": emb(n_num, d),
            "num_miss": emb(n_num, 4, d),
            "cat_tables": [emb(len(self.spec.cat_vocab[v]) + 1, d)
                           for v in self.spec.cat_vars],
            "cat_miss": emb(n_cat, 4, d),
            "W1": dense(3 * d + 1, h1), "b1": np.zeros(h1),
            "W2": dense(h1, h2), "b2": np.zeros(h2),
            "Wmu": dense(h2, n_heads) * 0.1, "bmu": np.zeros(n_heads),
            "Wlv": dense(h2, n_heads) * 0.1,
            "blv": np.full(n_heads, -0.5),
        }

    def embedding_state(self) -> dict:
        """Token embeddings, for T14 pretraining hand-off."""
        return {k: copy.deepcopy(self.params[k]) for k in
                ("num_base", "num_val", "num_miss", "cat_tables", "cat_miss")}

    def load_embedding_state(self, state: dict) -> None:
        if self.params is None:
            raise RuntimeError("fit (or _init_params) before loading embeddings")
        for k, v in state.items():
            if np.shape(v) != np.shape(self.params[k]) and k != "cat_tables":
                raise ValueError(f"embedding shape mismatch for {k}")
            self.params[k] = copy.deepcopy(v)

    # -- forward / backward ---------------------------------------------------
    def _tokens(self, prepared: PreparedData):
        p = self.params
        n = prepared.n
        d = self.config.nn_embedding_dim
        z = (prepared.numeric - self.numeric_mean) / self.numeric_std
        z = np.clip(np.where(np.isnan(z), 0.0, z), -6, 6)
        observed = ~np.isnan(prepared.numeric)
        bucket = status_bucket(prepared.numeric_status)  # 0..4
        num_tokens = np.where(
            observed[:, :, None],
            p["num_base"][None] + z[:, :, None] * p["num_val"][None],
            p["num_miss"][np.arange(len(self.spec.numeric_vars))[None, :],
                          np.maximum(bucket - 1, 0)])
        cat_tokens = np.empty((n, len(self.spec.cat_vars), d))
        cat_bucket = status_bucket(prepared.cat_status)
        for j in range(len(self.spec.cat_vars)):
            codes = prepared.cat_code[:, j]
            obs = codes >= 0
            cat_tokens[obs, j] = p["cat_tables"][j][codes[obs]]
            cat_tokens[~obs, j] = p["cat_miss"][j, np.maximum(cat_bucket[~obs, j] - 1, 0)]
        tokens = np.concatenate([num_tokens, cat_tokens], axis=1)
        token_observed = np.concatenate(
            [observed, prepared.cat_code >= 0], axis=1)
        cache = {"z": z, "observed": observed, "bucket": bucket,
                 "cat_bucket": cat_bucket, "token_observed": token_observed}
        return tokens, cache

    def _forward(self, prepared: PreparedData, train: bool,
                 rng: np.random.Generator | None = None):
        p = self.params
        tokens, cache = self._tokens(prepared)
        t = tokens.shape[1]
        # Mean over all tokens, mean over observed tokens only (so a sparse
        # panel's signal is not diluted by missing tokens), scaled sum, and
        # the observed fraction.
        obs = cache["token_observed"].astype(float)
        obs_count = np.maximum(obs.sum(axis=1, keepdims=True), 1.0)
        pooled = np.concatenate(
            [tokens.mean(axis=1),
             (tokens * obs[:, :, None]).sum(axis=1) / obs_count,
             tokens.sum(axis=1) / np.sqrt(t),
             obs_count / t], axis=1)
        h1_pre = pooled @ p["W1"] + p["b1"]
        h1 = np.maximum(h1_pre, 0)
        drop1 = np.ones_like(h1)
        if train and self.config.nn_dropout > 0:
            keep = 1 - self.config.nn_dropout
            drop1 = (rng.random(h1.shape) < keep) / keep
            h1 = h1 * drop1
        h2_pre = h1 @ p["W2"] + p["b2"]
        h2 = np.maximum(h2_pre, 0)
        drop2 = np.ones_like(h2)
        if train and self.config.nn_dropout > 0:
            keep = 1 - self.config.nn_dropout
            drop2 = (rng.random(h2.shape) < keep) / keep
            h2 = h2 * drop2
        mu = h2 @ p["Wmu"] + p["bmu"]
        logvar_raw = h2 @ p["Wlv"] + p["blv"]
        logvar = np.clip(logvar_raw, LOGVAR_MIN, LOGVAR_MAX)
        cache.update({"tokens_shape": tokens.shape, "pooled": pooled,
                      "h1_pre": h1_pre, "h1": h1, "drop1": drop1,
                      "h2_pre": h2_pre, "h2": h2, "drop2": drop2,
                      "logvar_raw": logvar_raw})
        return mu, logvar, cache

    def _loss_and_grads(self, prepared: PreparedData, y_std: np.ndarray,
                        mask: np.ndarray, weight: np.ndarray,
                        train: bool = False,
                        rng: np.random.Generator | None = None):
        p = self.params
        mu, logvar, cache = self._forward(prepared, train, rng)
        var = np.exp(logvar)
        err = np.where(mask, y_std - mu, 0.0)
        w = np.where(mask, weight, 0.0)
        denom = w.sum(axis=0)
        active = denom > 0
        n_active = max(int(active.sum()), 1)
        per_head = np.where(
            active,
            (w * 0.5 * (logvar + err ** 2 / var)).sum(axis=0)
            / np.maximum(denom, 1e-12), 0.0)
        wd = self.config.nn_weight_decay
        reg = 0.5 * wd * sum(float(np.sum(p[k] ** 2))
                             for k in ("W1", "W2", "Wmu", "Wlv", "num_val"))
        loss = float(per_head.sum() / n_active + reg)

        scale = np.where(active, 1.0 / np.maximum(denom, 1e-12), 0.0) / n_active
        dmu = -w * err / var * scale[None, :]
        dlogvar = w * 0.5 * (1 - err ** 2 / var) * scale[None, :]
        dlogvar[(cache["logvar_raw"] <= LOGVAR_MIN)
                | (cache["logvar_raw"] >= LOGVAR_MAX)] = 0.0

        grads = _tree_map(np.zeros_like, p)
        h2, h1, pooled = cache["h2"], cache["h1"], cache["pooled"]
        grads["Wmu"] = h2.T @ dmu + wd * p["Wmu"]
        grads["bmu"] = dmu.sum(axis=0)
        grads["Wlv"] = h2.T @ dlogvar + wd * p["Wlv"]
        grads["blv"] = dlogvar.sum(axis=0)
        dh2 = (dmu @ p["Wmu"].T + dlogvar @ p["Wlv"].T) * cache["drop2"]
        dh2_pre = dh2 * (cache["h2_pre"] > 0)
        grads["W2"] = h1.T @ dh2_pre + wd * p["W2"]
        grads["b2"] = dh2_pre.sum(axis=0)
        dh1 = (dh2_pre @ p["W2"].T) * cache["drop1"]
        dh1_pre = dh1 * (cache["h1_pre"] > 0)
        grads["W1"] = pooled.T @ dh1_pre + wd * p["W1"]
        grads["b1"] = dh1_pre.sum(axis=0)
        dpooled = dh1_pre @ p["W1"].T

        d = self.config.nn_embedding_dim
        n_tokens = cache["tokens_shape"][1]
        obs = cache["token_observed"].astype(float)
        obs_count = np.maximum(obs.sum(axis=1, keepdims=True), 1.0)
        dtokens = (dpooled[:, :d][:, None, :] / n_tokens
                   + dpooled[:, d:2 * d][:, None, :]
                   * (obs / obs_count)[:, :, None]
                   + dpooled[:, 2 * d:3 * d][:, None, :] / np.sqrt(n_tokens))
        n_num = len(self.spec.numeric_vars)
        dnum = dtokens[:, :n_num]
        observed, bucket, z = cache["observed"], cache["bucket"], cache["z"]
        grads["num_base"] = np.where(observed[:, :, None], dnum, 0).sum(axis=0)
        grads["num_val"] = (np.where(observed[:, :, None], dnum, 0)
                            * z[:, :, None]).sum(axis=0) + wd * p["num_val"]
        miss_idx = np.maximum(bucket - 1, 0)
        for b in range(4):
            sel = (~observed) & (miss_idx == b)
            grads["num_miss"][:, b] = np.where(sel[:, :, None], dnum, 0).sum(axis=0)
        dcat = dtokens[:, n_num:]
        cat_bucket = cache["cat_bucket"]
        for j in range(len(self.spec.cat_vars)):
            codes = prepared.cat_code[:, j]
            obs = codes >= 0
            np.add.at(grads["cat_tables"][j], codes[obs], dcat[obs, j])
            miss = np.maximum(cat_bucket[:, j] - 1, 0)
            for b in range(4):
                sel = (~obs) & (miss == b)
                grads["cat_miss"][j, b] = dcat[sel, j].sum(axis=0)
        return loss, grads

    # -- training -------------------------------------------------------------
    def _label_matrices(self, prepared: PreparedData):
        heads = self.config.head_specs()
        y = np.zeros((prepared.n, len(heads)))
        mask = np.zeros((prepared.n, len(heads)), dtype=bool)
        weight = np.zeros((prepared.n, len(heads)))
        for j, head in enumerate(heads):
            y_t = transform_y(head, prepared.labels[head.name])
            y[:, j] = np.where(np.isfinite(y_t),
                               (y_t - self.label_mean[head.name])
                               / self.label_std[head.name], 0.0)
            mask[:, j] = prepared.label_mask[head.name]
            weight[:, j] = prepared.label_weight[head.name]
        return y, mask, weight

    def fit(self, df: pd.DataFrame) -> "MissingTokenNN":
        rng = np.random.default_rng(self.config.seed)
        self.spec = build_feature_spec(self.config, learn_country_vocab(df))
        prepared = prepare(df, self.spec, self.config)

        trainable = prepared.row_trainable
        observed = ~np.isnan(prepared.numeric[trainable])
        counts = observed.sum(axis=0)
        sums = np.nansum(np.where(observed, prepared.numeric[trainable], 0), axis=0)
        self.numeric_mean = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
        diff = np.where(observed, prepared.numeric[trainable] - self.numeric_mean, 0)
        var = (diff ** 2).sum(axis=0) / np.maximum(counts, 1)
        self.numeric_std = np.where(counts > 1, np.sqrt(np.maximum(var, 1e-6)), 1.0)
        self.numeric_std = np.maximum(self.numeric_std, 1e-3)

        head_report = {}
        for head in self.config.head_specs():
            mask = prepared.label_mask[head.name]
            y_t = transform_y(head, prepared.labels[head.name])[mask]
            if len(y_t) > 0:
                self.label_mean[head.name] = float(np.mean(y_t))
                self.label_std[head.name] = float(max(np.std(y_t), 1e-3))
                self.trained_heads.add(head.name)
            else:
                self.label_mean[head.name] = 0.0
                self.label_std[head.name] = 1.0
            head_report[head.name] = {"n_label_rows": int(mask.sum()),
                                      "trained": head.name in self.trained_heads}

        self.params = self._init_params(rng)
        y, mask, weight = self._label_matrices(prepared)

        idx = np.flatnonzero(trainable)
        rng.shuffle(idx)
        n_val = int(len(idx) * self.config.nn_val_frac) \
            if len(idx) >= 200 else 0
        val_idx, train_idx = idx[:n_val], idx[n_val:]

        adam_m = _tree_map(np.zeros_like, self.params)
        adam_v = _tree_map(np.zeros_like, self.params)
        step = 0
        best_val, best_params, history = np.inf, None, []
        for epoch in range(self.config.nn_epochs):
            rng.shuffle(train_idx)
            epoch_losses = []
            for start in range(0, len(train_idx), self.config.nn_batch_size):
                batch_idx = train_idx[start:start + self.config.nn_batch_size]
                batch = augment_rows(_slice(prepared, batch_idx),
                                     self.config, rng)
                loss, grads = self._loss_and_grads(
                    batch, y[batch_idx], mask[batch_idx], weight[batch_idx],
                    train=True, rng=rng)
                step += 1
                lr = self.config.nn_learning_rate
                b1, b2, eps = 0.9, 0.999, 1e-8

                def adam_update(param, grad, m, v):
                    m_new = b1 * m + (1 - b1) * grad
                    v_new = b2 * v + (1 - b2) * grad ** 2
                    m_hat = m_new / (1 - b1 ** step)
                    v_hat = v_new / (1 - b2 ** step)
                    return param - lr * m_hat / (np.sqrt(v_hat) + eps), m_new, v_new

                updated = _tree_map(adam_update, self.params, grads, adam_m, adam_v)
                # _tree_map returns tuples at leaves; unpack the three trees.
                def take(tree, i):
                    if isinstance(tree, dict):
                        return {k: take(v, i) for k, v in tree.items()}
                    if isinstance(tree, list):
                        return [take(v, i) for v in tree]
                    return tree[i]

                self.params = take(updated, 0)
                adam_m = take(updated, 1)
                adam_v = take(updated, 2)
                epoch_losses.append(loss)
            record = {"epoch": epoch, "train_loss": float(np.mean(epoch_losses))}
            if n_val:
                val_loss, _ = self._loss_and_grads(
                    _slice(prepared, val_idx), y[val_idx], mask[val_idx],
                    weight[val_idx], train=False)
                record["val_loss"] = float(val_loss)
                if val_loss < best_val:
                    best_val = val_loss
                    best_params = copy.deepcopy(self.params)
            history.append(record)
        if best_params is not None:
            self.params = best_params

        self.calibration = CalibrationTerms(
            shrinkage_k=self.config.calibration_shrinkage_k,
            residual_source="in_sample")
        self._fit_calibration(prepared)
        self.report = {
            "family": self.family,
            "n_rows": prepared.n,
            "n_row_trainable": int(trainable.sum()),
            "n_train_rows": int(len(train_idx)),
            "n_val_rows": int(n_val),
            "heads": head_report,
            "history": history,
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
        prepared = prepare(df, self.spec, self.config)
        self.calibration = CalibrationTerms(
            shrinkage_k=self.config.calibration_shrinkage_k,
            residual_source=residual_source)
        self._fit_calibration(prepared)
        self.report["calibration"] = self.calibration.summary()

    def _predict_transformed(self, prepared: PreparedData) -> dict:
        mu_std, logvar, _ = self._forward(prepared, train=False)
        out = {}
        for j, head in enumerate(self.config.head_specs()):
            if head.name not in self.trained_heads:
                continue
            mu_t = mu_std[:, j] * self.label_std[head.name] \
                + self.label_mean[head.name]
            sigma_t = np.exp(0.5 * logvar[:, j]) * self.label_std[head.name]
            out[head.name] = (mu_t, mu_t - Z90 * sigma_t, mu_t + Z90 * sigma_t)
        return out
