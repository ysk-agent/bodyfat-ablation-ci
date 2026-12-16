"""Grid-G cell driver: one matrix cell -> metrics.json only.

Cell spec via CELL_JSON env: {kind, seed, asym, leaves, min_child,
drop_family, lr, n_est, reg_lambda, max_bin, subsample, colsample}
kind: seed|asym|leaves|lofo|combo (params compose regardless of kind).
Base: condition 14, log BF%, age 18-49, wave3 random5 folds + era-out.
No predictions/weights leave the job; only aggregate metrics are written.
"""
import json, os, sys, time
sys.path.insert(0, "results/ablation")
import numpy as np
import lightgbm as lgb
from run_ablation import Data, conditions, augmented, build_matrix, metrics, PARAMS, SEED

cell = json.loads(os.environ.get("CELL_JSON", "{}"))
t0 = time.time()
data = Data()
cond = {c.name: c for c in conditions(data)}["14_classical_sexnorm"]

drop_family = cell.get("drop_family")
if drop_family:
    fam = set(data.families.get(drop_family, []))
    cond.derived = [d for d in cond.derived if d not in fam]
    cond.variants = [v for v in cond.variants if v.get("family") != drop_family]
    cond.name = f"14_lofo_{drop_family}"

params = dict(PARAMS)
for k_src, k_dst in (("leaves", "num_leaves"), ("min_child", "min_child_samples"),
                     ("lr", "learning_rate"), ("n_est", "n_estimators"),
                     ("reg_lambda", "reg_lambda"), ("max_bin", "max_bin"),
                     ("subsample", "subsample"), ("colsample", "colsample_bytree")):
    if cell.get(k_src) is not None:
        params[k_dst] = cell[k_src]
params["n_jobs"] = 4
asym = float(cell.get("asym") or 0)


def asym_objective(ratio, gate):
    def fobj(preds, dataset):
        t = dataset.get_label(); w = dataset.get_weight()
        if w is None:
            w = np.ones_like(t)
        c = np.where(preds > t, 1.0 + (ratio - 1.0) * gate, 1.0)
        return w * c * (preds - t), w * c
    return fobj


def fit_predict(train, test, fold_seed):
    X, names, rows, w = augmented(data, cond, train, fold_seed)
    finite = np.isfinite(X).sum(0)
    keep = np.where(finite > 0)[0]
    keep = keep[np.nanstd(X[:, keep], axis=0) > 0]
    Xk, names_k = X[:, keep], [names[i] for i in keep]
    p = dict(params); n_round = p.pop("n_estimators")
    if asym > 1:
        sex = data.frame.sex_recorded.to_numpy()
        gate = np.where(sex[rows] == "male",
                        1.0 / (1.0 + np.exp(-(16.0 - data.y[rows]) / 3.0)), 0.0)
        p["objective"] = asym_objective(asym, gate)
    ds = lgb.Dataset(Xk, label=data.logy[rows], weight=w, feature_name=names_k)
    booster = lgb.train(p, ds, num_boost_round=n_round)
    Xt, _ = build_matrix(data, cond, test, train)
    return np.clip(np.exp(booster.predict(Xt[:, keep])), 0.1, 100.0)


f = data.frame
eligible = np.where(f.age_years.to_numpy() <= 49)[0]
fold_id = f.fold_random5.to_numpy()
pred = np.full(len(f), np.nan)
for k in range(5):
    test = np.array([i for i in eligible if fold_id[i] == k])
    train = np.array([i for i in eligible if fold_id[i] != k])
    pred[test] = fit_predict(train, test, SEED + 1000 * k)
era_pred = np.full(len(f), np.nan)
for era in ("1999-2006", "2011-2016", "2017-2018"):
    test = np.array([i for i in eligible if data.period[i] == era])
    train = np.array([i for i in eligible
                      if data.period[i] is not None and data.period[i] != era])
    era_pred[test] = fit_predict(train, test, SEED + 777)

sex = f.sex_recorded.to_numpy(); bmi = f.bmi_kg_m2.to_numpy(float)
y = data.y
hosomacho = ((sex == "male") & (y <= 15) & (bmi >= 21.5)) | \
            ((sex == "female") & (y <= 25) & (bmi >= 20.5))


def sl(mask, p=pred):
    idx = np.where(mask & np.isfinite(p))[0]
    return metrics(y[idx], p[idx]) if len(idx) else None


out = {
    "cell": cell, "seed": SEED, "seconds": round(time.time() - t0, 1),
    "overall": sl(np.ones(len(f), bool)),
    "female": sl(sex == "female"), "male": sl(sex == "male"),
    "men_le13": sl((sex == "male") & (y <= 13)),
    "men_13_18": sl((sex == "male") & (y > 13) & (y <= 18)),
    "women_le25": sl((sex == "female") & (y <= 25)),
    "hosomacho": sl(hosomacho),
    "hosomacho_female": sl(hosomacho & (sex == "female")),
    "lean_lt15": sl(y < 15),
    "era_out": sl(np.ones(len(f), bool), era_pred),
    "era_out_men_le13": sl((sex == "male") & (y <= 13), era_pred),
    "era_out_hosomacho": sl(hosomacho, era_pred),
    "fold_mae": [sl(fold_id == k)["mae"] for k in range(5)],
}
with open("metrics.json", "w") as fh:
    json.dump(out, fh, indent=1)
print("CELL_DONE " + json.dumps({"cell": cell, "mae": out["overall"]["mae"],
      "era": out["era_out"]["mae"], "men13": out["men_le13"]["mae"],
      "hoso_bias": out["hosomacho"]["bias"]}))
