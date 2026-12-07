"""Diagnostic: why does mapping transfer (MT) degrade at intermediate lags?

Hypothesis: the reference group's map (a_t, b_t) is fitted only on concentrations it has already seen.
When groups 2..G are at a higher concentration than anything group 1 has observed so far, the map
is extrapolated (and the SPS30 response is not perfectly linear over the full range), so the error
grows. For lag 0 and lag n/2 this happens rarely; for lags of 20-80 minutes it happens often.

For every pair and lag, using the first grouping of scheme R and the identity harmoniser, the script
reports the share of minutes in which the reading of group 2 exceeds the largest reading group 1 has
seen so far, and the RMSE inside and outside that set.

Usage: python src/diagnose_mapping.py
"""
import itertools

import numpy as np
import pandas as pd

from grouping import make_runs
from metrics import rmse
from preprocess import Preprocessor
from run_experiments import load_data
from transfer import apply_map, lag_index, online_linear_map
from utils import load_config, p


def main():
    cfg = load_config()
    data = load_data(cfg)
    c2 = cfg["phase2"]
    sch = cfg["sampling"]["schemes"]["R"]
    groups = make_runs("R", 1, len(cfg["data"]["sensors"]), sch["n_groups"], sch["group_size"], cfg["seed"])[0]
    g0 = groups[0]
    rows = []
    for A, B in itertools.permutations(data, 2):
        prep = Preprocessor(cfg["method"]["mice_max_iter"], cfg["seed"]).fit(data[A][0])
        XB = prep.imputer.transform(data[B][0]); yB = data[B][1]; n = len(yB)
        s0 = XB[:, g0].mean(axis=1)
        a, b = online_linear_map(yB, s0, c2["mapping"]["min_points"], c2["mapping"]["min_sd_ugm3"])
        seen_max = np.maximum.accumulate(s0)
        for lag in [l for l in c2["lag_sweep"]["lags"]]:
            L = n // 2 if lag == "half" else int(lag)
            idx = lag_index(n, L)
            for g in groups[1:]:
                h = XB[idx][:, g].mean(axis=1)
                f = apply_map(a, b, h, h)
                ready = ~np.isnan(a)
                beyond = ready & (h > seen_max * 1.05)
                inside = ready & ~beyond
                rows.append(dict(A=A, B=B, lag=str(lag), group=g,
                                 pct_beyond=100 * beyond.mean(),
                                 rmse_inside=rmse(yB[idx][inside], f[inside]) if inside.any() else np.nan,
                                 rmse_beyond=rmse(yB[idx][beyond], f[beyond]) if beyond.sum() > 2 else np.nan))
    d = pd.DataFrame(rows)
    out = d.groupby("lag")[["pct_beyond", "rmse_inside", "rmse_beyond"]].mean()
    out = out.reindex([str(l) for l in c2["lag_sweep"]["lags"]])
    tdir = p(cfg["output"]["phase2_tables_dir"])
    out.round(2).to_csv(tdir / "diagnostic_mapping_lag.csv")
    print(out.round(1))


if __name__ == "__main__":
    main()
