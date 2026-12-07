"""Phase 2 sensitivity analyses (run after run_phase2.py; reuse its task function).

1. Lag sweep: how quickly each transfer degrades as the concentration seen by groups 2..G moves
   away from the concentration seen by the reference group (lag = 0 is the paper's protocol).
   Models LR and GBR, first `n_runs` groupings of scheme R.
2. Gain-range sensitivity: the augmentation range k_range was fixed before the full experiment;
   here it is varied to show how much the conclusions depend on it. Model GBR.

Usage:
    python src/run_sensitivity.py
"""
import argparse
import copy
import itertools
import time

import pandas as pd
from joblib import Parallel, delayed

from run_experiments import load_data
from run_phase2 import make_groupings, run_task
from utils import load_config, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config()
    data = load_data(cfg)
    tdir = p(cfg["output"]["phase2_tables_dir"]); tdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- 1. lag sweep
    ls = cfg["phase2"]["lag_sweep"]
    runs = make_groupings(cfg, [ls["scheme"]], ls["n_runs"])
    lags = {b: {f"lag_{l}": (len(y) // 2 if l == "half" else int(l)) for l in ls["lags"]} for b, (_, y) in data.items()}
    tasks = list(itertools.product(cfg["data"]["aerosols"], ["GBR", "LR"]))
    out = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run_task)(A, m, data, runs, cfg, lags) for A, m in tasks)
    pd.DataFrame([r for o in out for r in o[0]]).to_csv(tdir / "lag_sweep.csv.gz", index=False)
    print(f"lag sweep done in {time.time() - t0:.0f} s", flush=True)

    # ---- 2. gain-range sensitivity
    ks = cfg["phase2"]["k_range_sensitivity"]
    runs = make_groupings(cfg, [ks["scheme"]], ks["n_runs"])
    lags = {b: {k: (len(y) // 2 if v == "half" else int(v)) for k, v in cfg["phase2"]["protocols"].items()}
            for b, (_, y) in data.items()}
    jobs = []
    for kr in ks["ranges"]:
        c = copy.deepcopy(cfg)
        c["phase2"]["augmentation"]["k_range"] = kr
        for A in cfg["data"]["aerosols"]:
            jobs.append((kr, A, c))
    out = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run_task)(A, "GBR", data, runs, c, lags) for _, A, c in jobs)
    rows = []
    for (kr, _, _), o in zip(jobs, out):
        for r in o[0]:
            rows.append(dict(r, k_lo=kr[0], k_hi=kr[1]))
    pd.DataFrame(rows).to_csv(tdir / "k_range_sensitivity.csv.gz", index=False)
    print(f"all sensitivity runs done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
