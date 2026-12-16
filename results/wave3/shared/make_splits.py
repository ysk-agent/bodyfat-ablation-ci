"""Frozen wave-3 split definition. Run once; all families consume splits.parquet.

Person-level 5-fold: deterministic hash of record_id within
(dataset_id, sex_recorded, adult) strata, seed 20261216.
LODO / NHANES cycle / era schemes are derived from dataset_id and
dataset_cycle_wave columns carried in the same file.
"""
import hashlib, json
import pandas as pd

SEED = 20261216
SRC = "data/pooled/pooled_wide.parquet"
OUT = "results/wave3/shared/splits.parquet"

def fold_of(record_id: str) -> int:
    h = hashlib.sha256(f"{SEED}:{record_id}".encode()).hexdigest()
    return int(h[:8], 16) % 5

def era(cycle: str) -> str:
    early = {"1999-2000","2001-2002","2003-2004","2005-2006"}
    late = {"2011-2012","2013-2014","2015-2016","2017-2018"}
    if cycle in early: return "nhanes_early_1999_2006"
    if cycle in late: return "nhanes_late_2011_2018"
    return "other"

df = pd.read_parquet(SRC, columns=["record_id","dataset_id","dataset_cycle_wave",
                                   "record_kind","sex_recorded","age_years"])
df["adult"] = df["age_years"] >= 18
df["fold_random5"] = [fold_of(r) for r in df["record_id"]]
df["nhanes_era"] = [era(c) if d == "nhanes" else "other"
                    for d, c in zip(df["dataset_id"], df["dataset_cycle_wave"])]
df.to_parquet(OUT, index=False)
summary = {
    "seed": SEED, "rows": int(len(df)),
    "individual": int((df.record_kind == "individual").sum()),
    "adult_individual": int(((df.record_kind == "individual") & df.adult).sum()),
    "fold_counts_adult_individual": df[(df.record_kind=="individual") & df.adult]
        .fold_random5.value_counts().sort_index().astype(int).to_dict(),
}
print(json.dumps(summary, indent=2))
