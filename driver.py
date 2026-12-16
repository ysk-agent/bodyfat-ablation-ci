import json, os, sys
sys.path.insert(0, "results/ablation")
from run_ablation import Data, conditions, run_condition
data = Data()
cond = {c.name: c for c in conditions(data)}["14_classical_sexnorm"]
summary = run_condition(data, cond)
summary["seed"] = int(os.environ.get("ABLATION_SEED", "20261216"))
with open("metrics.json", "w") as fh:
    json.dump(summary, fh, indent=1, default=str)
print(json.dumps({"seed": summary["seed"], "mae": summary["overall"]["mae"],
                  "female_mae": summary["female"]["mae"]}))
