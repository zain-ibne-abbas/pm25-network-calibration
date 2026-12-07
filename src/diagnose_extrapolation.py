"""Diagnostic: why do tree models (RF, GBR) barely improve after calibration?

Hypothesis: the calibration models take the reference group's error r_e as an input. In the known
environment (A) the prediction errors are small (a few ug/m3), but in the unknown environment (B)
the reference group's error r_e' can be hundreds of ug/m3 because the A-trained model is biased on
B. Tree models cannot output values outside the range of their training targets, so their
correction is capped; linear regression extrapolates.

For every A -> B pair and every model this script uses ONE fixed set of groups (run 0 of scheme R)
and reports:
  * range of r_e in A (out-of-fold) and of r_e' in B,
  * share of B timestamps where |r_e'| exceeds the largest |r_e| seen in training,
  * largest correction the calibration model produced vs the largest correction needed.
"""
import numpy as np
import pandas as pd

from calibration import KnownEnvironment
from grouping import make_runs
from preprocess import Preprocessor
from run_experiments import load_data
from utils import load_config, p


def main():
    cfg = load_config()
    data = load_data(cfg)
    sch = cfg["sampling"]["schemes"]["R"]
    groups = make_runs("R", 1, len(cfg["data"]["sensors"]), sch["n_groups"], sch["group_size"], cfg["seed"])[0]
    g0, g1 = groups[0], groups[1]
    rows = []
    for A in data:
        XA_raw, yA = data[A]
        prep = Preprocessor(cfg["method"]["mice_max_iter"], cfg["seed"]).fit(XA_raw)
        XA = prep.transform(XA_raw)
        for model in cfg["method"]["models"]:
            env = KnownEnvironment(XA, yA, model, cfg, cfg["seed"])
            r_e = env.oof_error(g0)
            for B in data:
                if B == A:
                    continue
                XB_raw, yB = data[B]
                XB = prep.transform(XB_raw)
                r_e_p = yB - env.prediction(g0).predict(XB[:, g0])
                needed = yB - env.prediction(g1).predict(XB[:, g1])           # true error of group 2
                given = env.fit_calibration(g1, g0).predict(np.column_stack([XB[:, g1], r_e_p]))
                rows.append(dict(
                    A=A, B=B, model=model,
                    r_e_train_min=r_e.min(), r_e_train_max=r_e.max(),
                    r_e_test_min=r_e_p.min(), r_e_test_max=r_e_p.max(),
                    pct_test_outside_train=100 * np.mean(np.abs(r_e_p) > np.abs(r_e).max()),
                    max_abs_correction_needed=np.abs(needed).max(),
                    max_abs_correction_given=np.abs(given).max(),
                    corr_needed_vs_ref_error=np.corrcoef(needed, r_e_p)[0, 1]))
    out = pd.DataFrame(rows)
    out.round(2).to_csv(p(cfg["output"]["tables_dir"]) / "diagnostic_extrapolation.csv", index=False)
    print(out.groupby("model")[["pct_test_outside_train", "max_abs_correction_needed",
                                "max_abs_correction_given", "corr_needed_vs_ref_error"]].mean().round(2))


if __name__ == "__main__":
    main()
