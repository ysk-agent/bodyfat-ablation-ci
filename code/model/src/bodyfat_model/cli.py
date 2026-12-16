"""Command line: generate synthetic data, train, predict.

Examples:
  uv run python -m bodyfat_model generate-synthetic --n 4000 --out syn.parquet
  uv run python -m bodyfat_model train --family gbm --data pooled.parquet --out model.pkl
  uv run python -m bodyfat_model train --family nn --synthetic 4000 --out model.pkl
  uv run python -m bodyfat_model predict --model model.pkl --data panel.csv --out pred.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .base import BaseModel
from .config import ModelConfig
from .contract import validate_frame
from .gbm import GBMModel
from .nn import MissingTokenNN
from .synthetic import generate_synthetic


def _read(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _write(df: pd.DataFrame, path: str) -> None:
    if path.endswith(".parquet"):
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bodyfat_model")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate-synthetic")
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--out", required=True)

    p = sub.add_parser("train")
    p.add_argument("--family", choices=["gbm", "nn"], required=True)
    p.add_argument("--data", help="pooled Parquet/CSV (T11 contract)")
    p.add_argument("--synthetic", type=int, metavar="N",
                   help="train on N synthetic rows instead of --data")
    p.add_argument("--out", required=True)
    p.add_argument("--include-ancestry", action="store_true")
    p.add_argument("--include-bia", action="store_true")
    p.add_argument("--epochs", type=int, help="NN epochs override")
    p.add_argument("--max-iter", type=int, help="GBM iterations override")
    p.add_argument("--report", help="also write training report JSON here")

    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True,
                   help="any subset of contract columns (CSV/Parquet)")
    p.add_argument("--out", required=True)
    p.add_argument("--apply-calibration", action="store_true",
                   help="apply known-source calibration intercepts "
                        "(default: new population, b=0, tau-widened)")

    args = parser.parse_args(argv)

    if args.command == "generate-synthetic":
        df = generate_synthetic(args.n, args.seed)
        _write(df, args.out)
        print(json.dumps({"rows": len(df), "columns": len(df.columns),
                          "contract_issues": validate_frame(df)}))
        return 0

    if args.command == "train":
        config = ModelConfig(include_ancestry=args.include_ancestry,
                             include_bia=args.include_bia)
        if args.epochs:
            config.nn_epochs = args.epochs
        if args.max_iter:
            config.gbm_max_iter = args.max_iter
        df = generate_synthetic(args.synthetic) if args.synthetic \
            else _read(args.data)
        issues = validate_frame(df)
        model = GBMModel(config) if args.family == "gbm" \
            else MissingTokenNN(config)
        model.fit(df)
        model.save(args.out)
        summary = {"family": args.family, "rows": len(df),
                   "contract_issues": issues,
                   "heads": model.report["heads"],
                   "calibration_tau": model.report["calibration"]["tau_by_head"]}
        print(json.dumps(summary, default=str))
        if args.report:
            Path(args.report).write_text(
                json.dumps(model.report, indent=2, default=str))
        return 0

    if args.command == "predict":
        model = BaseModel.load(args.model)
        df = _read(args.data)
        pred = model.predict(df, apply_calibration=args.apply_calibration)
        _write(pred, args.out)
        print(json.dumps({"rows": len(pred), "columns": list(pred.columns)}))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
