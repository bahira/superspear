#!/usr/bin/env python
"""PySR side of the standard-benchmark head-to-head (superspear#62).

Mirrors standard/run-spear.ts: same 14 tasks (datasets/<id>.train.csv|test.csv
from standard/manifest.json), same seeds, same candidate-evaluation budget
ladder, same success criterion (test NMSE <= 1e-3).

Protocol:
  * one PySRRegressor per (task, seed), warm_start=True, refit once per budget
    tier with max_evals=<tier>. The search state (populations, hall of fame,
    cycle counters) is carried across refits, so tier k sees exactly the
    search that tier k-1 stopped; checkpoints are snapshots of the best
    equation (model_selection="accuracy" = lowest train loss) at each tier.
  * parallelims="serial", deterministic=True, random_state=seed.
  * operators aligned with the SPEAR runner: binary + - * /, unary
    exp sin cos sqrt log atan; maxdepth=5.
  * PySR defaults kept where the plan did not ask to align them
    (populations=31 islands x population_size=27, parsimony, mutation rates).
  * budget unit = candidate evaluations as counted by PySR itself
    (SymbolicRegression.jl check_max_evals), which includes its
    constant-optimization evals; SPEAR counts evolve fitness calls only.
    Caveat documented in standard/README.md; wall-clock is reported
    secondarily per run.

Usage:
  python run-pysr-standard.py                       # full grid
  python run-pysr-standard.py --tasks nguyen_1 --seeds 1 --budgets 500,1000
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OPS_BINARY = ["+", "-", "*", "/"]
OPS_UNARY = ["exp", "sin", "cos", "sqrt", "log", "atan"]


def load_manifest():
    with open(HERE / "manifest.json") as f:
        return json.load(f)


def nmse_stats(pred, y):
    """Return dict testMse/testNmse/success; non-finite predictions count as failure."""
    pred = np.asarray(pred, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(pred)
    if not finite.all():
        return {"testMse": None, "testNmse": None, "success": False, "finiteFrac": float(finite.mean())}
    d = pred - y
    mse = float((d * d).mean())
    var = float(y.var())
    nmse = mse / var if var > 0 else math.inf
    return {"testMse": mse, "testNmse": nmse, "success": bool(nmse <= 1e-3), "finiteFrac": 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--budgets", default="500,1000,2000,4000,8000,16000")
    ap.add_argument("--ncycles", type=int, default=20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="one task/seed, tiny budgets, print details")
    args = ap.parse_args()

    from pysr import PySRRegressor

    manifest = load_manifest()
    wanted = set(args.tasks.split(",")) if args.tasks else None
    tasks = [t for t in manifest["tasks"] if not wanted or t["id"] in wanted]
    seeds = [int(s) for s in args.seeds.split(",")]
    budgets = sorted(int(b) for b in args.budgets.split(","))
    out = Path(args.out) if args.out else HERE / "results-pysr.json"

    runs = []
    t_start = time.time()
    for task in tasks:
        tid = task["id"]
        vars_ = task["variables"]
        train = pd.read_csv(HERE / task["trainFile"])
        test = pd.read_csv(HERE / task["testFile"])
        Xtr, ytr = train[vars_].values, train["y"].values
        Xte, yte = test[vars_].values, test["y"].values
        yte_var = float(yte.var())
        for seed in seeds:
            t0 = time.time()
            model = PySRRegressor(
                binary_operators=OPS_BINARY,
                unary_operators=OPS_UNARY,
                model_selection="accuracy",
                random_state=seed,
                deterministic=True,
                parallelism="serial",
                warm_start=True,
                maxdepth=5,
                ncycles_per_iteration=args.ncycles,
                populations=31,
                population_size=27,
                verbosity=0,
                temp_equation_file=True,
            )
            checkpoints = []
            for tier in budgets:
                model.max_evals = tier
                model.fit(Xtr, ytr, variable_names=vars_)
                try:
                    pred = model.predict(Xte)
                    sym = str(model.sympy())
                except Exception as e:  # noqa: BLE001
                    pred = np.full(len(yte), np.nan)
                    sym = f"<predict failed: {e}>"
                stats = nmse_stats(pred, yte)
                # train loss of the selected equation (PySR's own selection signal)
                train_loss = None
                try:
                    row = model.get_best()
                    train_loss = float(row["loss"]) if row is not None else None
                except Exception:
                    train_loss = None
                checkpoints.append(
                    {
                        "budget": tier,
                        "trainLoss": train_loss,
                        "formula": sym[:400],
                        **stats,
                    }
                )
                print(
                    f"{tid} seed {seed} tier {tier}: testNmse={stats['testNmse'] if stats['testNmse'] is None else format(stats['testNmse'], '.3e')}"
                    f" succ={stats['success']} t={time.time()-t0:.0f}s",
                    flush=True,
                )
                if args.smoke and tier == budgets[-1]:
                    break
            runs.append(
                {
                    "task": tid,
                    "family": task["family"],
                    "seed": seed,
                    "wallMs": int((time.time() - t0) * 1000),
                    "checkpoints": checkpoints,
                }
            )
    payload = {
        "engine": "pysr",
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "protocol": {
            "metric": "NMSE = MSE / variance(y_test) via model.predict of the selected equation",
            "successCriterion": "test NMSE <= 1e-3",
            "budgetUnit": "PySR max_evals (candidate evals incl. constant optimization)",
            "budgets": budgets,
            "seeds": seeds,
            "pysr": {
                "binary_operators": OPS_BINARY,
                "unary_operators": OPS_UNARY,
                "model_selection": "accuracy",
                "maxdepth": 5,
                "ncycles_per_iteration": args.ncycles,
                "populations": 31,
                "population_size": 27,
                "deterministic": True,
                "parallelism": "serial",
                "warm_start": "tiered refits carrying search state",
            },
            "tasks": [t["id"] for t in tasks],
        },
        "wallMs": int((time.time() - t_start) * 1000),
        "runs": runs,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"PySR: {len(runs)} runs -> {out}", flush=True)


if __name__ == "__main__":
    main()
