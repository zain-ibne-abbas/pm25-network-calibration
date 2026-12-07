"""Run every experiment of the reproduction.

For each ordered aerosol pair (A -> B), model (LR, RF, GBR), sampling scheme (R, NR, R2) and run:
  * train prediction + calibration models on A (known environment),
  * evaluate on B (unknown environment) before and after calibration,
  * also record metrics on the subset of B timestamps inside A's training range ("in_train_range"),
  * also record two reference points that the paper does not report:
      raw     - the uncalibrated sensor readings (group mean) vs the reference,
      in_env  - an "ideal" prediction model trained on B itself (out-of-fold), i.e. what you would
                get if every group had its own reference instrument in B. Upper bound for context.

Usage:
    python src/run_experiments.py            # full run (100 runs per scheme)
    python src/run_experiments.py --quick    # 3 runs per scheme, for a fast smoke test
"""
import argparse
import itertools
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import KFold

from calibration import KnownEnvironment, UnknownEnvironments
from grouping import make_runs
from metrics import group_metrics
from models import make_model
from preprocess import Preprocessor
from utils import load_config, p


def load_data(cfg):
    df = pd.read_csv(p(cfg["data"]["processed_file"]), parse_dates=["time"])
    sensors = cfg["data"]["sensors"]
    by_aer = {a: (df.loc[df.aerosol == a, sensors].to_numpy(float), df.loc[df.aerosol == a, "ref_pm25"].to_numpy(float))
              for a in cfg["data"]["aerosols"]}
    return by_aer


def in_env_oof(XB, yB, g, model_name, cfg, seed, cache):
    """Out-of-fold predictions of a prediction model trained on B itself (upper-bound reference)."""
    if g not in cache:
        kf = KFold(n_splits=cfg["method"]["oof_folds"], shuffle=True, random_state=seed)
        base = make_model(model_name, cfg, seed)
        oof = np.empty_like(yB)
        for tr, te in kf.split(XB):
            oof[te] = clone(base).fit(XB[tr][:, g], yB[tr]).predict(XB[te][:, g])
        cache[g] = oof
    return cache[g]


def run_task(A, model_name, data, runs_by_scheme, cfg):
    seed = cfg["seed"]
    min_mean = cfg["evaluation"]["cv_min_mean_ugm3"]
    XA_raw, yA = data[A]
    prep = Preprocessor(cfg["method"]["mice_max_iter"], seed).fit(XA_raw)
    XA = prep.transform(XA_raw)
    env = KnownEnvironment(XA, yA, model_name, cfg, seed)

    records, scatter = [], []
    Bs = [b for b in data if b != A]
    XB = {b: prep.transform(data[b][0]) for b in Bs}
    yB = {b: data[b][1] for b in Bs}
    unk = UnknownEnvironments(env, XB, yB)
    t_pred = 0.0
    for B in Bs:
        XB_raw = data[B][0]
        oracle_cache = {}
        # timestamps whose raw readings stay inside the range seen in training (A): no extrapolation needed
        in_range = XB_raw.max(axis=1) <= XA_raw.max()
        for scheme, runs in runs_by_scheme.items():
            for k, groups in enumerate(runs):
                t0 = time.perf_counter()
                before, after = unk.run(groups, B)
                t_pred += time.perf_counter() - t0
                raw = np.array([XB_raw[:, g].mean(axis=1) for g in groups[1:]])
                ideal = np.array([in_env_oof(XB[B], yB[B], g, model_name, cfg, seed, oracle_cache) for g in groups[1:]])
                for stage, arr in (("raw", raw), ("before", before), ("after", after), ("in_env", ideal)):
                    m = group_metrics(yB[B], arr, min_mean)
                    records.append(dict(A=A, B=B, model=model_name, scheme=scheme, run=k, stage=stage,
                                        subset="all", n=len(yB[B]), **m))
                    if 2 < in_range.sum() < len(yB[B]):
                        m = group_metrics(yB[B][in_range], arr[:, in_range], min_mean)
                        records.append(dict(A=A, B=B, model=model_name, scheme=scheme, run=k, stage=stage,
                                            subset="in_train_range", n=int(in_range.sum()), **m))
                if k == 0 and scheme in ("R", "NR"):
                    for gi in range(len(groups) - 1):
                        scatter.append(pd.DataFrame(dict(A=A, B=B, model=model_name, scheme=scheme, group=gi + 2,
                                                         ref=yB[B], raw=raw[gi], before=before[gi], after=after[gi])))
    timing = dict(A=A, model=model_name, n_fits=env.n_fits, fit_seconds=env.fit_seconds,
                  mean_fit_ms=1000 * env.fit_seconds / max(env.n_fits, 1), unknown_env_seconds=t_pred,  # includes fitting calibration models on first use

                  n_imputed_train=prep.n_imputed_fit)
    return records, pd.concat(scatter) if scatter else pd.DataFrame(), timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()

    cfg = load_config()
    data = load_data(cfg)
    n_sensors = len(cfg["data"]["sensors"])
    n_runs = 3 if args.quick else cfg["sampling"]["n_runs"]
    runs_by_scheme = {s: make_runs(s, n_runs, n_sensors, v["n_groups"], v["group_size"], cfg["seed"] + i)
                      for i, (s, v) in enumerate(cfg["sampling"]["schemes"].items())}

    tasks = list(itertools.product(cfg["data"]["aerosols"], cfg["method"]["models"]))
    t0 = time.time()
    out = Parallel(n_jobs=args.jobs, verbose=10)(
        delayed(run_task)(A, m, data, runs_by_scheme, cfg) for A, m in tasks)
    print(f"Total time: {time.time() - t0:.0f} s")

    tag = "_quick" if args.quick else ""
    tdir = p(cfg["output"]["tables_dir"]); tdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r for o in out for r in o[0]]).to_csv(tdir / f"runs_long{tag}.csv", index=False)
    pd.concat([o[1] for o in out]).to_csv(tdir / f"scatter_run0{tag}.csv.gz", index=False)
    pd.DataFrame([o[2] for o in out]).to_csv(tdir / f"timing{tag}.csv", index=False)
    groups_rows = [dict(scheme=s, run=k, group=gi + 1, sensors=" ".join(cfg["data"]["sensors"][j] for j in g))
                   for s, runs in runs_by_scheme.items() for k, gs in enumerate(runs) for gi, g in enumerate(gs)]
    pd.DataFrame(groups_rows).to_csv(tdir / f"groupings{tag}.csv", index=False)
    print("Saved results to", tdir)


if __name__ == "__main__":
    main()
