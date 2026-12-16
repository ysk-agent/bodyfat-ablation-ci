"""Ablation training wave (2026-12-16). LightGBM only, log BF% target.

Conditions and decisions: research/feature-engineering/ablation-decisions.md.
Sequential, checkpointed per condition under results/ablation/<condition>/.
No external access. Run:
  uv run --project code/model --no-sync python results/ablation/run_ablation.py [--only name,...]
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/ablation"
for p in ("code/model/src", "code/lgbm-custom/src", "code/processed-features/src",
          "results/wave3/gbm_lgbm/.venv/lib/python3.12/site-packages"):
    sys.path.insert(0, str(ROOT / p))

import numpy as np
import pandas as pd
import lightgbm as lgb
from bodyfat_model.config import ModelConfig
from bodyfat_model.contract import build_feature_spec, learn_country_vocab, prepare
from bodyfat_model.gbm import feature_matrix
from bodyfat_model.masking import augment_rows, keep_only
from lgbm_custom.objectives import LogTargetSquaredLoss
from lgbm_custom.constraints import build_constraint_params

SEED = int(os.environ.get("ABLATION_SEED", "20261216"))
PARAMS = dict(objective="regression", n_estimators=100, learning_rate=0.09,
              num_leaves=31, min_child_samples=20, reg_lambda=1.0, max_bin=32,
              subsample=1.0, colsample_bytree=1.0, random_state=SEED,
              n_jobs=2, verbosity=-1)
AUG_FRAC = 0.5
LABEL_EXCLUDE = {  # P10 likely-error rows where the error is in the label
    "statlib:182", "statlib:48", "statlib:76", "statlib:96", "statlib:172",
    "statlib:169", "nhanes:1999-2000:8626", "nhanes:1999-2000:8941",
    "nhanes:2003-2004:24383", "nhanes:2005-2006:33271"}
HEIGHT_MISSING = {"statlib:42"}
ANSUR_RATIOS = {  # segment length / height, female / male (P3)
    "upper_arm": (0.2053, 0.2071), "thigh": (0.2433, 0.2349),
    "calf": (0.2371, 0.2365)}
MINIMAL_NUM = {"age_years", "height_cm", "weight_kg", "neck_circ_cm",
               "waist_circ_cm", "abdomen_circ_cm", "hip_buttock_circ_cm",
               "upper_arm_circ_cm", "thigh_circ_cm", "skinfold_biceps_mm",
               "skinfold_triceps_mm", "skinfold_subscapular_mm",
               "skinfold_suprailiac_mm"}
MINIMAL_CAT = {"sex_recorded", "waist_site_code", "hip_site_code",
               "neck_site_code", "upper_arm_site_code", "thigh_site_code",
               "circumference_method", "skinfold_caliper_type"}
WH_NUM, WH_CAT = {"waist_circ_cm", "height_cm", "age_years"}, {"sex_recorded", "waist_site_code"}


def period(cycle: str) -> str | None:
    if cycle in ("1999-2000", "2001-2002", "2003-2004", "2005-2006"):
        return "1999-2006"
    if cycle in ("2011-2012", "2013-2014", "2015-2016"):
        return "2011-2016"
    if cycle == "2017-2018":
        return "2017-2018"
    return None


class Data:
    def __init__(self):
        df = pd.read_parquet(ROOT / "data/pooled/pooled_wide.parquet")
        sp = pd.read_parquet(ROOT / "results/wave3/shared/splits.parquet")[["record_id", "fold_random5"]]
        df = df.merge(sp, on="record_id", how="left", validate="one_to_one")
        fv = pd.read_parquet(ROOT / "data/pooled/features_v1.parquet")
        df = df.merge(fv, on="record_id", how="left", validate="one_to_one",
                      suffixes=("", "__fv"))
        lab = ((df.record_kind == "individual")
               & (df["label_bodyfat_pct_incl_breast__status"] == 0)
               & df.label_bodyfat_pct_incl_breast.notna()
               & (df.label_bodyfat_pct_incl_breast > 0)
               & df.age_years.between(18, 49)
               & ~df.record_id.isin(LABEL_EXCLUDE))
        self.frame = df[lab].reset_index(drop=True)
        f = self.frame
        # statlib:42 height digit error -> height missing, height-derived NaN
        self.reg = pd.read_csv(ROOT / "research/feature-engineering/p1-canonical-registry.csv")
        height_derived = [r.canonical_name for r in self.reg.itertuples()
                          if "height_cm" in str(r.required_source_variables)]
        mask = f.record_id.isin(HEIGHT_MISSING)
        for c in ["height_cm", "bmi_kg_m2", "waist_height_ratio",
                  "relative_fat_mass_pct", "deurenberg_bodyfat_pct"] + height_derived:
            if c in f.columns:
                f.loc[mask, c] = np.nan
        if "height_cm__status" in f.columns:
            f.loc[mask, "height_cm__status"] = 6
        # fixed two-site skinfold sum replaces available-site sum as primary
        f["skinfold_sum_mm"] = f["skinfold_sum_triceps_subscapular_mm"]
        # ANSUR segment ratios: recompute segment volume proxies sex-specifically
        female = (f.sex_recorded == "female").to_numpy()
        for seg, circ in (("upper_arm", "upper_arm_circ_cm"),
                          ("thigh", "thigh_circ_cm"), ("calf", "calf_circ_cm")):
            ratio = np.where(female, ANSUR_RATIOS[seg][0], ANSUR_RATIOS[seg][1])
            vol = ratio * f.height_cm * f[circ] ** 2 / (4 * np.pi)
            for name in (f"segment_volume_{seg}_cm3",
                         f"segment_volume_{seg}_height_proportion_cm3"):
                if name in f.columns:
                    f[name] = vol
        self.y = f.label_bodyfat_pct_incl_breast.to_numpy(float)
        self.logy = np.log(self.y)
        tier_w = {1: 1.0, 2: 1.0, 3: 0.5, 4: 0.2, 5: 0.0}
        self.w = f.label_tier_bodyfat.map(tier_w).fillna(0.5).to_numpy(float)
        self.period = f.dataset_cycle_wave.map(period).to_numpy(object)
        cfg = ModelConfig(seed=SEED)
        self.cfg = cfg
        self.spec = build_feature_spec(cfg, learn_country_vocab(f))
        assert not ({"dataset_id", "dataset_cycle_wave"} &
                    (set(self.spec.numeric_vars) | set(self.spec.cat_vars)))
        self.prep = prepare(f, self.spec, cfg)
        self.base_X, self.base_names = feature_matrix(self.prep)
        self.base_X = self.base_X.astype(np.float32)
        # registry families (canonical, in features_v1, not baseline numeric)
        base_num = set(self.spec.numeric_vars)
        fam = {}
        for r in self.reg.itertuples():
            if r.registry_status != "canonical" or r.canonical_name not in f.columns:
                continue
            if r.canonical_name in base_num:
                continue
            name = "shell" if "shell" in r.canonical_name else r.family
            fam.setdefault(name, []).append(r.canonical_name)
        self.families = {k: sorted(set(v)) for k, v in fam.items()}
        # source variables per derived feature (for masking propagation)
        self.sources = {}
        for r in self.reg.itertuples():
            src = [s for s in str(r.required_source_variables).split(";") if s and s != "nan"]
            self.sources[r.canonical_name] = src
        # sex-normalized variant specs
        vn = pd.read_csv(ROOT / "code/processed-features/src/bodyfat_processed_features/sex_normalized_variants.csv")
        self.variants = vn.to_dict("records")
        print(json.dumps({"frame_rows": len(f), "female": int(female.sum()),
                          "male": int((~female).sum()),
                          "periods": pd.Series(self.period).value_counts(dropna=False).to_dict(),
                          "families": {k: len(v) for k, v in self.families.items()},
                          "base_features": len(self.base_names)}), flush=True)

    def col(self, name: str) -> np.ndarray:
        if not hasattr(self, "_col_cache"):
            self._col_cache, self._z_cache = {}, {}
        if name not in self._col_cache:
            f = self.frame
            self._col_cache[name] = (
                pd.to_numeric(f[name], errors="coerce").to_numpy(np.float32)
                if name in f.columns
                else np.full(len(f), np.nan, np.float32))
        return self._col_cache[name]


def slice_prep(p, idx):
    from bodyfat_model.contract import PreparedData
    return PreparedData(spec=p.spec, numeric=p.numeric[idx],
                        numeric_status=p.numeric_status[idx],
                        cat_code=p.cat_code[idx], cat_status=p.cat_status[idx],
                        labels={k: v[idx] for k, v in p.labels.items()},
                        label_mask={k: v[idx] for k, v in p.label_mask.items()},
                        label_weight={k: v[idx] for k, v in p.label_weight.items()},
                        calibration_key=p.calibration_key[idx] if p.calibration_key is not None else None,
                        row_trainable=p.row_trainable[idx] if p.row_trainable is not None else None,
                        age_years=p.age_years[idx], record_id=p.record_id[idx], issues=[])


class Condition:
    """Feature set definition: base columns kept/dropped + derived + variants."""

    def __init__(self, name, derived=(), drop_base=(), variants=(),
                 variant_ref="sex", modification=None, age_hi=49,
                 subset_period=None, description=""):
        self.name, self.derived = name, list(derived)
        self.drop_base = list(drop_base)          # base-name prefixes or exact
        self.variants = list(variants)            # variant dicts
        self.variant_ref = variant_ref
        self.modification = modification
        self.age_hi, self.subset_period = age_hi, subset_period
        self.description = description


def base_keep(data: Data, cond: Condition) -> list[int]:
    keep = []
    for i, n in enumerate(data.base_names):
        if any(n == d or n.startswith(d + "=") for d in cond.drop_base):
            continue
        keep.append(i)
    return keep


def build_matrix(data: Data, cond: Condition, idx, train_idx,
                 panel="as_observed", aug_dropped=None):
    """Matrix for rows idx. Variant reference stats from train_idx only.
    aug_dropped: dict source_var -> bool array over idx (augmented rows)."""
    keep = base_keep(data, cond)
    names = [data.base_names[i] for i in keep]
    if panel == "as_observed":
        X = data.base_X[np.ix_(idx, keep)].copy()
    else:
        num, cat = (MINIMAL_NUM, MINIMAL_CAT) if panel == "minimal" else (WH_NUM, WH_CAT)
        p = keep_only(slice_prep(data.prep, idx), num, cat,
                      np.random.default_rng(SEED))
        Xall, _ = feature_matrix(p)
        X = Xall[:, keep].astype(np.float32)
        panel_keep = num | cat
    cols = [X]
    f = data.frame
    for name in cond.derived:
        v = data.col(name)[idx].copy()
        if panel != "as_observed":
            src = data.sources.get(name, [])
            if src and not set(src) <= panel_keep:
                v[:] = np.nan
        if aug_dropped is not None:
            for s in data.sources.get(name, []):
                if s in aug_dropped:
                    v[aug_dropped[s]] = np.nan
        cols.append(v.reshape(-1, 1)); names.append(name)
    # sex-normalized variants, reference from train fold only
    sex = f.sex_recorded.to_numpy()
    age_band = pd.cut(f.age_years, [17, 29, 39, 49], labels=["18-29", "30-39", "40-49"]).astype(str).to_numpy()
    if not hasattr(data, "_z_cache"):
        data._z_cache = {}
    train_key = hashlib.sha256(train_idx.tobytes()).hexdigest()[:16]
    for var in cond.variants:
        cache_key = (var["variant_name"], cond.variant_ref, train_key)
        if cache_key in data._z_cache:
            z = data._z_cache[cache_key]
        else:
            base = data.col(var["base_feature"]).astype(float)
            if var["scale"] == "log":
                base = np.where(base > 0, np.log(base), np.nan)
            ref_key = sex if cond.variant_ref == "sex" else np.array(
                [f"{s}|{a}" for s, a in zip(sex, age_band)])
            z = np.full(len(f), np.nan)
            for key in np.unique(ref_key[train_idx]):
                tr = train_idx[ref_key[train_idx] == key]
                vals = base[tr]; vals = vals[np.isfinite(vals)]
                if len(vals) < 30 or np.std(vals) == 0:
                    continue
                rows = ref_key == key
                z[rows] = (base[rows] - vals.mean()) / vals.std()
            data._z_cache[cache_key] = z
        v = z[idx].astype(np.float32)
        if panel != "as_observed":
            src = data.sources.get(var["base_feature"], [var["base_feature"]])
            if src and not set(src) <= panel_keep:
                v[:] = np.nan
        if aug_dropped is not None:
            for s in data.sources.get(var["base_feature"], [var["base_feature"]]):
                if s in aug_dropped:
                    v[aug_dropped[s]] = np.nan
            if "sex_recorded" in aug_dropped and cond.variant_ref == "sex":
                pass  # sex is the reference, not an input value; keep z
        cols.append(v.reshape(-1, 1)); names.append(var["variant_name"])
    return np.hstack(cols).astype(np.float32), names


def augmented(data: Data, cond: Condition, train_idx, fold_seed: int):
    """Original train rows + masked copy of AUG_FRAC of them (P2 propagation)."""
    rng = np.random.default_rng(fold_seed)
    aug_idx = np.sort(rng.choice(train_idx, size=int(AUG_FRAC * len(train_idx)),
                                 replace=False))
    p_aug = augment_rows(slice_prep(data.prep, aug_idx), data.cfg, rng)
    X_aug_base, _ = feature_matrix(p_aug)
    keep = base_keep(data, cond)
    # dropped sources: observed originally, missing after augmentation
    dropped = {}
    for j, var in enumerate(data.spec.numeric_vars):
        was = np.isfinite(data.prep.numeric[aug_idx, j])
        now = np.isfinite(p_aug.numeric[:, j])
        if (was & ~now).any():
            dropped[var] = was & ~now
    for j, var in enumerate(data.spec.cat_vars):
        was = data.prep.cat_code[aug_idx, j] >= 0
        now = p_aug.cat_code[:, j] >= 0
        if (was & ~now).any():
            dropped[var] = was & ~now
    X_orig, names = build_matrix(data, cond, train_idx, train_idx)
    # augmented derived/variant part via build_matrix, base part from p_aug
    X_aug_full, _ = build_matrix(data, cond, aug_idx, train_idx,
                                 aug_dropped=dropped)
    X_aug_full[:, :len(keep)] = X_aug_base[:, keep].astype(np.float32)
    X = np.vstack([X_orig, X_aug_full])
    rows = np.concatenate([train_idx, aug_idx])
    w = data.w[rows] / (1.0 + AUG_FRAC)
    return X, names, rows, w


def fit_predict(data, cond, train_idx, test_idx, fold_seed):
    X, names, rows, w = augmented(data, cond, train_idx, fold_seed)
    # drop all-NaN / zero-variance columns for this fold
    finite = np.isfinite(X).sum(0)
    keep = np.where(finite > 0)[0]
    keep = keep[np.nanstd(X[:, keep], axis=0) > 0]
    Xk, names_k = X[:, keep], [names[i] for i in keep]
    params = dict(PARAMS)
    init_train = init_test = None
    fobj = None
    y_train = data.logy[rows]
    if cond.modification == "custom_log_objective":
        fobj = LogTargetSquaredLoss().train_objective()
        y_train = data.y[rows]  # objective logs internally
        params.pop("objective")
    elif cond.modification == "monotonicity":
        spec = {}
        for n in names_k:
            if (n.startswith(("waist_circ", "abdomen_circ", "skinfold_",
                              "shell_fraction", "shell_to_core"))
                    or n in ("bmi_kg_m2", "waist_height_ratio", "waist_hip_ratio",
                             "relative_fat_mass_pct", "deurenberg_bodyfat_pct",
                             "lean_waist_age_bodyfat_pct",
                             "lean_waist_triceps_age_bodyfat_pct",
                             "nagamine_suzuki_bodyfat_pct", "weight_kg")):
                spec[n] = 1
        params.update(build_constraint_params(names_k, monotone_spec=spec))
    elif cond.modification == "interaction":
        sex_cols = [n for n in names_k if n.startswith("sex_recorded=")]
        wh_cols = [n for n in names_k if n in ("weight_kg", "height_cm", "bmi_kg_m2")]
        groups = [[n for n in names_k if n not in sex_cols],
                  [n for n in names_k if n not in wh_cols]]
        params.update(build_constraint_params(names_k, allowed_groups=groups))
    elif cond.modification == "classical_init":
        rfm = data.col("relative_fat_mass_pct").astype(float)
        med = np.nanmedian(data.logy[train_idx])
        init_all = np.where(np.isfinite(rfm) & (rfm > 0), np.log(rfm), med)
        init_train, init_test = init_all[rows], init_all[test_idx]
    ds = lgb.Dataset(Xk, label=y_train, weight=w, feature_name=names_k,
                     init_score=init_train)
    if fobj is not None:
        params["objective"] = fobj
    booster = lgb.train(params, ds, num_boost_round=params.pop("n_estimators"))
    preds = {}
    for panel in ("as_observed", "minimal", "waist_height_only"):
        Xt, _ = build_matrix(data, cond, test_idx, train_idx, panel=panel)
        raw = booster.predict(Xt[:, keep])
        if init_test is not None:
            raw = raw + init_test
        preds[panel] = np.clip(np.exp(raw), 0.1, 100.0)
    return booster, names_k, keep, preds


def metrics(y, p):
    e = p - y
    return {"n": int(len(y)), "mae": float(np.mean(np.abs(e))),
            "rmse": float(np.sqrt(np.mean(e ** 2))), "bias": float(np.mean(e))}


def run_condition(data: Data, cond: Condition) -> dict:
    t0 = time.time()
    out_dir = OUT / cond.name
    out_dir.mkdir(parents=True, exist_ok=True)
    f = data.frame
    eligible = np.where(f.age_years.to_numpy() <= cond.age_hi)[0]
    if cond.subset_period:
        eligible = np.array([i for i in eligible if data.period[i] == cond.subset_period])
    folds = []
    if cond.subset_period:
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(eligible)
        for k in range(5):
            test = np.sort(perm[k::5]); train = np.sort(np.setdiff1d(eligible, test))
            folds.append((f"fold{k}", train, test))
    else:
        fold_id = f.fold_random5.to_numpy()
        for k in range(5):
            test = np.array([i for i in eligible if fold_id[i] == k])
            train = np.array([i for i in eligible if fold_id[i] != k])
            folds.append((f"fold{k}", train, test))
    pred_rows, gain_rows, perm_rows = [], [], []
    for fi, (fold, train, test) in enumerate(folds):
        booster, names_k, keep, preds = fit_predict(
            data, cond, train, test, SEED + 1000 * fi)
        booster.save_model(str(out_dir / f"booster_{fold}.txt"))
        gain = booster.feature_importance(importance_type="gain")
        split = booster.feature_importance(importance_type="split")
        for n, g, s in zip(names_k, gain, split):
            gain_rows.append({"fold": fold, "feature": n, "gain": float(g),
                              "splits": int(s)})
        # permutation importance on test fold, as-observed
        Xt, _ = build_matrix(data, cond, test, train)
        Xt = Xt[:, keep]
        base_mae = np.mean(np.abs(preds["as_observed"] - data.y[test]))
        rng = np.random.default_rng(SEED + fi)
        init_test = None
        if cond.modification == "classical_init":
            rfm = data.col("relative_fat_mass_pct").astype(float)
            med = np.nanmedian(data.logy[train])
            init_all = np.where(np.isfinite(rfm) & (rfm > 0), np.log(rfm), med)
            init_test = init_all[test]
        for j, n in enumerate(names_k):
            if not np.isfinite(Xt[:, j]).any():
                continue
            Xp = Xt.copy(); Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            raw_p = booster.predict(Xp)
            if init_test is not None:
                raw_p = raw_p + init_test
            pp = np.clip(np.exp(raw_p), 0.1, 100)
            perm_rows.append({"fold": fold, "feature": n,
                              "mae_increase": float(np.mean(np.abs(pp - data.y[test])) - base_mae)})
        for panel, p in preds.items():
            pred_rows.append(pd.DataFrame({
                "record_id": f.record_id.to_numpy()[test], "fold": fold,
                "panel": panel, "y_true": data.y[test], "y_pred": p,
                "sex_recorded": f.sex_recorded.to_numpy()[test],
                "age_years": f.age_years.to_numpy()[test],
                "period": data.period[test],
                "dataset_id": f.dataset_id.to_numpy()[test]}))
    pred = pd.concat(pred_rows, ignore_index=True)
    pred.to_parquet(out_dir / "predictions.parquet", index=False)
    pd.DataFrame(gain_rows).to_csv(out_dir / "gain_importance.csv", index=False)
    pd.DataFrame(perm_rows).to_csv(out_dir / "permutation_importance.csv", index=False)
    # leave-one-era-out (NHANES periods; train on other periods only)
    era_rows = []
    if not cond.subset_period:
        for era in ("1999-2006", "2011-2016", "2017-2018"):
            test = np.array([i for i in eligible if data.period[i] == era])
            train = np.array([i for i in eligible
                              if data.period[i] is not None and data.period[i] != era])
            booster, names_k, keep, preds = fit_predict(
                data, cond, train, test, SEED + 777)
            booster.save_model(str(out_dir / f"booster_era_out_{era}.txt"))
            era_rows.append(pd.DataFrame({
                "record_id": f.record_id.to_numpy()[test], "fold": f"era_out_{era}",
                "panel": "as_observed", "y_true": data.y[test],
                "y_pred": preds["as_observed"],
                "sex_recorded": f.sex_recorded.to_numpy()[test],
                "age_years": f.age_years.to_numpy()[test],
                "period": data.period[test],
                "dataset_id": f.dataset_id.to_numpy()[test]}))
        era_pred = pd.concat(era_rows, ignore_index=True)
        era_pred.to_parquet(out_dir / "predictions_era_out.parquet", index=False)
    else:
        era_pred = pd.DataFrame()
    # metrics table
    rows = []
    def add(scheme, panel, slice_type, slice_value, sub):
        if len(sub):
            rows.append({"scheme": scheme, "panel": panel,
                         "slice_type": slice_type, "slice_value": slice_value,
                         **metrics(sub.y_true.to_numpy(), sub.y_pred.to_numpy())})
    for panel in ("as_observed", "minimal", "waist_height_only"):
        sub = pred[pred.panel == panel]
        add("random5", panel, "overall", "all", sub)
        for sex in ("female", "male"):
            add("random5", panel, "sex", sex, sub[sub.sex_recorded == sex])
        add("random5", panel, "lean_band", "bf<15", sub[sub.y_true < 15])
        add("random5", panel, "lean_band", "bf15-20", sub[sub.y_true.between(15, 20)])
        for lo, hi in ((18, 29), (30, 39), (40, 49)):
            add("random5", panel, "age_band", f"{lo}-{hi}",
                sub[sub.age_years.between(lo, hi)])
        for per in ("1999-2006", "2011-2016", "2017-2018"):
            add("random5", panel, "period", per, sub[sub.period == per])
    if len(era_pred):
        add("era_out", "as_observed", "overall", "all", era_pred)
        for era in ("1999-2006", "2011-2016", "2017-2018"):
            add("era_out", "as_observed", "period", era, era_pred[era_pred.period == era])
        for sex in ("female", "male"):
            add("era_out", "as_observed", "sex", sex, era_pred[era_pred.sex_recorded == sex])
    mtab = pd.DataFrame(rows)
    mtab.to_csv(out_dir / "metrics.csv", index=False)
    # fold variance + calibration intercepts (leave-fold-out, log space, k=50)
    ao = pred[pred.panel == "as_observed"]
    fold_mae = [metrics(g.y_true.to_numpy(), g.y_pred.to_numpy())["mae"]
                for _, g in ao.groupby("fold")]
    calib = {}
    resid_log = np.log(ao.y_true) - np.log(ao.y_pred)
    for fold in sorted(ao.fold.unique()):
        other = resid_log[ao.fold != fold]
        calib[fold] = float(other.sum() / (len(other) + 50))
    summary = {
        "condition": cond.name, "description": cond.description,
        "seconds": round(time.time() - t0, 1),
        "n_test_oof": int(len(ao)),
        "overall": metrics(ao.y_true.to_numpy(), ao.y_pred.to_numpy()),
        "female": metrics(ao[ao.sex_recorded == "female"].y_true.to_numpy(),
                          ao[ao.sex_recorded == "female"].y_pred.to_numpy()),
        "male": metrics(ao[ao.sex_recorded == "male"].y_true.to_numpy(),
                        ao[ao.sex_recorded == "male"].y_pred.to_numpy()),
        "lean_bf_lt15": metrics(ao[ao.y_true < 15].y_true.to_numpy(),
                                ao[ao.y_true < 15].y_pred.to_numpy()),
        "minimal_panel_mae": float(mtab[(mtab.panel == "minimal") &
                                        (mtab.slice_type == "overall")].mae.iloc[0]),
        "waist_height_panel_mae": float(mtab[(mtab.panel == "waist_height_only") &
                                             (mtab.slice_type == "overall")].mae.iloc[0]),
        "era_out_mae": (float(mtab[(mtab.scheme == "era_out") &
                                   (mtab.slice_type == "overall")].mae.iloc[0])
                        if len(era_pred) else None),
        "fold_mae": fold_mae, "fold_mae_sd": float(np.std(fold_mae)),
        "calibration_intercepts_log_leave_fold_out": calib,
    }
    config = {
        "condition": cond.name, "description": cond.description, "seed": SEED,
        "params": {k: v for k, v in PARAMS.items()},
        "target": "log bodyfat_pct_incl_breast", "age_range": [18, cond.age_hi],
        "subset_period": cond.subset_period, "modification": cond.modification,
        "variant_ref": cond.variant_ref if cond.variants else None,
        "derived_features": cond.derived, "drop_base": cond.drop_base,
        "variant_features": [v["variant_name"] for v in cond.variants],
        "augmentation": {"copies": 1, "row_frac": AUG_FRAC,
                         "policy": "augment_rows template mixture, dependency propagation via registry sources"},
        "label_exclude": sorted(LABEL_EXCLUDE),
        "height_missing": sorted(HEIGHT_MISSING),
        "skinfold_sum": "fixed triceps+subscapular",
        "ansur_segment_ratios": ANSUR_RATIOS,
        "splits": "wave3 fold_random5" if not cond.subset_period else "seeded 5-fold within 2017-2018",
        "era_out": "leave-one-period-out, NHANES periods 1999-2006/2011-2016/2017-2018, period never a feature",
        "breast_group": "excluded", "dataset_id_as_feature": False,
        "calibration": "leave-fold-out log intercepts, shrinkage k=50, not applied to predictions",
        "summary": summary,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=1, default=str))
    # feature list from fold0 booster
    names0 = sorted(set(pd.DataFrame(gain_rows).query("fold=='fold0'").feature))
    (out_dir / "feature_list.json").write_text(json.dumps(
        {"fold0_features": names0, "n_fold0": len(names0)}, indent=1))
    print("CONDITION_DONE " + json.dumps(summary), flush=True)
    return summary


def conditions(data: Data) -> list[Condition]:
    fam = data.families
    shape, geo, dens = fam.get("shape_ratio", []), fam.get("geometric_volume", []), fam.get("density_proxy", [])
    skin, shell, clas = fam.get("skinfold_transform", []), fam.get("shell", []), fam.get("classical_formula", [])
    age_f = fam.get("age_transform", [])
    all_fam = sorted(set(shape + geo + dens + skin + shell + clas))
    nonclas_var = [v for v in data.variants if v["family"] != "classical_formula"]
    clas_var = [v for v in data.variants if v["family"] == "classical_formula"]
    sex_src = [r.canonical_name for r in data.reg.itertuples()
               if "sex_recorded" in str(r.required_source_variables)]
    wh_drop = ["height_cm", "weight_kg", "bmi_kg_m2", "ponderal_index_kg_m3",
               "deurenberg_bodyfat_pct", "age_x_bmi"]
    conds = [
        Condition("01_baseline", description="Wave 3 feature set, log target, age 18-49"),
        Condition("02_plus_shape_ratio", derived=shape),
        Condition("03_plus_geometry_volume", derived=geo),
        Condition("04_plus_density_proxy", derived=dens),
        Condition("05_plus_skinfold_transform", derived=skin),
        Condition("06_plus_shell", derived=shell),
        Condition("07_plus_classical", derived=clas),
        Condition("08_cumulative_all_families", derived=all_fam,
                  description="baseline + shape+geometry+density+skinfold+shell+classical (age_transform excluded per decisions list)"),
        Condition("09_sex_processed", derived=[d for d in all_fam if d not in sex_src],
                  drop_base=["sex_recorded", "relative_fat_mass_pct",
                             "deurenberg_bodyfat_pct"],
                  variants=nonclas_var,
                  description="cumulative base; sex dummy and sex-conditioned classical dropped, sex-normalized variants added"),
        Condition("10_weight_height_processed",
                  derived=[d for d in all_fam if d not in wh_drop],
                  drop_base=wh_drop,
                  description="cumulative base; raw height/weight/BMI-form dropped, ratios and density proxies kept"),
        Condition("11_all_processed",
                  derived=[d for d in all_fam if d not in sex_src and d not in wh_drop],
                  drop_base=["sex_recorded", "relative_fat_mass_pct"] + wh_drop,
                  variants=nonclas_var),
        Condition("12_sexnorm_only",
                  derived=[d for d in all_fam
                           if d not in {v["base_feature"] for v in nonclas_var}],
                  drop_base=["sex_recorded"], variants=nonclas_var,
                  description="cumulative with raw bases replaced by sex-normalized variants, no sex dummy"),
        Condition("13_raw_plus_sexnorm", derived=all_fam, variants=nonclas_var),
        Condition("14_classical_sexnorm", derived=all_fam, variants=clas_var,
                  description="cumulative + classical-estimate normalized variants (own condition per decisions)"),
        Condition("15_sex_age_norm",
                  derived=[d for d in all_fam
                           if d not in {v["base_feature"] for v in nonclas_var}],
                  drop_base=["sex_recorded"], variants=nonclas_var,
                  variant_ref="sex_age",
                  description="sex x age band reference sensitivity"),
    ]
    hip_src = [r.canonical_name for r in data.reg.itertuples()
               if "hip_buttock_circ_cm" in str(r.required_source_variables)]
    hip_var = [v for v in data.variants if v["base_feature"] == "waist_hip_ratio"]
    nohip = [d for d in all_fam if d not in hip_src and "hip" not in d]
    conds += [
        Condition("16_hip_none_2017_2018", derived=nohip,
                  drop_base=["hip_buttock_circ_cm", "waist_hip_ratio"],
                  subset_period="2017-2018"),
        Condition("17_hip_raw_2017_2018", derived=nohip, subset_period="2017-2018",
                  description="waist_hip_ratio raw in baseline set"),
        Condition("18_hip_sexnorm_2017_2018", derived=nohip, variants=hip_var,
                  drop_base=["waist_hip_ratio"], subset_period="2017-2018"),
    ]
    return conds


def best_condition(summaries: dict) -> str:
    cands = {k: v for k, v in summaries.items()
             if k[:2] in {f"{i:02d}" for i in range(1, 16)}}
    return min(cands, key=lambda k: cands[k]["overall"]["mae"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    data = Data()
    conds = conditions(data)
    summaries = {}
    for cond in conds:
        done = OUT / cond.name / "config.json"
        if done.exists() and not args.force:
            summaries[cond.name] = json.loads(done.read_text())["summary"]
            print(f"SKIP done {cond.name} mae={summaries[cond.name]['overall']['mae']:.4f}", flush=True)
            continue
        if args.only and cond.name not in args.only.split(","):
            continue
        summaries[cond.name] = run_condition(data, cond)
    if len(summaries) < 15:
        print("PARTIAL", sorted(summaries), flush=True); return
    best_name = best_condition(summaries)
    print(f"BEST_FEATURE_CONDITION {best_name} mae={summaries[best_name]['overall']['mae']:.4f}", flush=True)
    base = {c.name: c for c in conds}[best_name]
    extra = [
        Condition("19_custom_log_objective", derived=base.derived,
                   drop_base=base.drop_base, variants=base.variants,
                   variant_ref=base.variant_ref,
                   modification="custom_log_objective",
                   description=f"on best feature condition {best_name}"),
        Condition("20_monotonicity", derived=base.derived,
                  drop_base=base.drop_base, variants=base.variants,
                  variant_ref=base.variant_ref, modification="monotonicity",
                  description=f"on best feature condition {best_name}"),
        Condition("21_interaction", derived=base.derived,
                  drop_base=base.drop_base, variants=base.variants,
                  variant_ref=base.variant_ref, modification="interaction",
                  description=f"on best feature condition {best_name}"),
        Condition("22_classical_init_score", derived=base.derived,
                  drop_base=base.drop_base, variants=base.variants,
                  variant_ref=base.variant_ref,
                  modification="classical_init",
                  description=f"RFM log init score on {best_name}"),
        Condition("23_age_18_39", derived=base.derived,
                  drop_base=base.drop_base, variants=base.variants,
                  variant_ref=base.variant_ref, age_hi=39,
                  description=f"age 18-39 sensitivity on {best_name}"),
    ]
    for cond in extra:
        done = OUT / cond.name / "config.json"
        if done.exists() and not args.force:
            summaries[cond.name] = json.loads(done.read_text())["summary"]
            print(f"SKIP done {cond.name}", flush=True); continue
        summaries[cond.name] = run_condition(data, cond)
    # 24 smearing correction from best condition OOF, leave-fold-out factor
    out_dir = OUT / "24_smearing_correction"
    if not (out_dir / "config.json").exists() or args.force:
        out_dir.mkdir(parents=True, exist_ok=True)
        pred = pd.read_parquet(OUT / best_name / "predictions.parquet")
        ao = pred[pred.panel == "as_observed"].copy()
        resid = np.log(ao.y_true) - np.log(ao.y_pred)
        factors = {}
        ao["y_pred_smeared"] = ao.y_pred
        for fold in sorted(ao.fold.unique()):
            other = resid[ao.fold != fold]
            factors[fold] = float(np.mean(np.exp(other)))
            ao.loc[ao.fold == fold, "y_pred_smeared"] = (
                ao.loc[ao.fold == fold, "y_pred"] * factors[fold])
        ao.to_parquet(out_dir / "predictions.parquet", index=False)
        summ = {"condition": "24_smearing_correction",
                "base_condition": best_name, "factors_leave_fold_out": factors,
                "overall_none": metrics(ao.y_true.to_numpy(), ao.y_pred.to_numpy()),
                "overall_smeared": metrics(ao.y_true.to_numpy(),
                                           ao.y_pred_smeared.to_numpy()),
                "female_smeared": metrics(
                    ao[ao.sex_recorded == "female"].y_true.to_numpy(),
                    ao[ao.sex_recorded == "female"].y_pred_smeared.to_numpy())}
        (out_dir / "config.json").write_text(json.dumps(
            {"seed": SEED, "summary": summ,
             "note": "no retraining; boosters are those of base condition",
             "base_condition": best_name}, indent=1))
        print("CONDITION_DONE " + json.dumps(summ), flush=True)
        summaries["24_smearing_correction"] = summ
    (OUT / "summary_all.json").write_text(json.dumps(summaries, indent=1, default=str))
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
