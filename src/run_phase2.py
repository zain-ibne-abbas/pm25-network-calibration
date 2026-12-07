"""Phase 2 experiments: additive error transfer (paper) vs shift augmentation vs mapping transfer,
under the co-located protocol of the paper and the concentration-decoupled protocol.

For each ordered aerosol pair A -> B, model (LR, RF, GBR), grouping scheme (R, NR), run (100) and
protocol (co-located, decoupled), the following estimates are scored for groups 2..G:

  raw          uncalibrated mean of the group's sensors
  before       prediction model trained on A                        (paper "before calibration")
  paper        before + learned additive calibration, Eq. 1-5       (paper "after", = Phase 1)
  paper_aug    as `paper`, calibration model trained with shift augmentation      [new]
  direct       before + r_e'  (additive transfer with no learned model; ablation) [new]
  mt           mapping transfer, harmonisation model of this model type           [new]
  mt_aug       mapping transfer, harmonisation trained with shift augmentation    [new]
  mt_identity  mapping transfer with identity harmonisation (no learned model)    [new]
  ideal        prediction model trained on B itself (out-of-fold): an upper bound

Usage:
    python src/run_phase2.py              # full run
    python src/run_phase2.py --quick      # 3 runs per scheme
"""
import argparse
import itertools
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from calibration import KnownEnvironment
from grouping import make_runs
from metrics import group_metrics
from models import make_model
from preprocess import Preprocessor
from run_experiments import load_data
from transfer import augmented_copies, apply_map, lag_index, online_linear_map
from utils import load_config, p


class AugKnownEnvironment(KnownEnvironment):
    """KnownEnvironment that also keeps its K-fold models, so that out-of-fold errors can be
    computed on the augmented (gain-shifted) copies of Aerosol A."""

    def __init__(self, XA, yA, model_name, cfg, seed, XA_aug):
        super().__init__(XA, yA, model_name, cfg, seed)
        self.XA_aug = XA_aug                              # list of scaled augmented copies
        self._folds, self._oof_aug = {}, {}

    def prediction(self, g):
        if g not in self._pred:
            X = self.XA[:, g]
            self._pred[g] = self._fit(X, self.yA)
            oof = np.empty_like(self.yA)
            folds = []
            for tr, te in self.kf.split(X):
                m = self._fit(X[tr], self.yA[tr])
                oof[te] = m.predict(X[te])
                folds.append((te, m))
            self._oof_err[g] = self.yA - oof
            self._folds[g] = folds
        return self._pred[g]

    def oof_error_aug(self, g):
        """Out-of-fold error of group g's prediction model on every augmented copy (concatenated)."""
        if g not in self._oof_aug:
            self.prediction(g)
            errs = []
            for Xa in self.XA_aug:
                pr = np.empty_like(self.yA)
                for te, m in self._folds[g]:
                    pr[te] = m.predict(Xa[te][:, g])
                errs.append(self.yA - pr)
            self._oof_aug[g] = np.concatenate(errs)
        return self._oof_aug[g]

    def calib_features(self, g, g0, augmented: bool):
        F = np.column_stack([self.XA[:, g], self.oof_error(g0)])
        t = self.oof_error(g)
        if not augmented:
            return F, t
        Fa = np.column_stack([np.vstack([Xa[:, g] for Xa in self.XA_aug]), self.oof_error_aug(g0)])
        return np.vstack([F, Fa]), np.concatenate([t, self.oof_error_aug(g)])


def run_task(A, model_name, data, runs_by_scheme, cfg, lags_by_B):
    seed = cfg["seed"]
    c2 = cfg["phase2"]
    min_mean = cfg["evaluation"]["cv_min_mean_ugm3"]
    XA_raw, yA = data[A]
    prep = Preprocessor(cfg["method"]["mice_max_iter"], seed).fit(XA_raw)
    XA = prep.transform(XA_raw)
    XA_imp = prep.imputer.transform(XA_raw)                       # raw units, gaps filled
    aug = augmented_copies(XA_imp, c2["augmentation"]["n_copies"], c2["augmentation"]["k_range"],
                           c2["augmentation"]["jitter_sd"], seed)
    XA_aug_scaled = [prep.scaler.transform(Xa) for Xa, _ in aug]
    env = AugKnownEnvironment(XA, yA, model_name, cfg, seed, XA_aug_scaled)
    base = make_model(model_name, cfg, seed)
    t_start = time.perf_counter()

    Bs = [b for b in data if b != A]
    XB = {b: prep.transform(data[b][0]) for b in Bs}
    XB_imp = {b: prep.imputer.transform(data[b][0]) for b in Bs}
    yB = {b: data[b][1] for b in Bs}

    cache_pred, cache_cal, cache_h, cache_map, cache_lr, cache_ideal = {}, {}, {}, {}, {}, {}

    def pred(g, b):                                                    # Eq. (1) in B
        if (g, b) not in cache_pred:
            cache_pred[(g, b)] = env.prediction(g).predict(XB[b][:, g])
        return cache_pred[(g, b)]

    def lr_before(g, b):                                               # fallback for MT before the map exists
        if (g, b) not in cache_lr:
            m = LinearRegression().fit(XA[:, g], yA)
            cache_lr[(g, b)] = m.predict(XB[b][:, g])
        return cache_lr[(g, b)]

    # Every (B, lag) combination the task will evaluate. Models are fitted once, used immediately for
    # all of them and then discarded; only predictions are cached (as in Phase 1). Keeping thousands
    # of fitted random forests in memory otherwise exhausts RAM. This changes no result.
    all_idx = {(b, lag): lag_index(len(yB[b]), lag) for b in Bs for lag in set(lags_by_B[b].values())}

    def calib(g, g0, b, augmented, lag):
        """Learned additive correction for group g (rows idx of B) given the reference group's
        error at the reference group's own minutes (0..n-1)."""
        key = (g, g0, augmented)
        if key not in cache_cal:
            F, t = env.calib_features(g, g0, augmented)
            m = clone(base).fit(F, t)
            cache_cal[key] = {(bb, ll): m.predict(np.column_stack([XB[bb][ix][:, g], yB[bb] - pred(g0, bb)]))  # Eq. (4)
                              for (bb, ll), ix in all_idx.items()}
        return cache_cal[key][(b, lag)]

    def harmoniser(g, g0, augmented, b, lag):
        """h_i(S_i) on rows idx of B: group g's scaled readings -> reference group's mean raw reading,
        learned in A."""
        key = (g, g0, augmented)
        if key not in cache_h:
            X, t = XA[:, g], XA_imp[:, g0].mean(axis=1)
            if augmented:
                X = np.vstack([X] + [Xs[:, g] for Xs in XA_aug_scaled])
                t = np.concatenate([t] + [Xa[:, g0].mean(axis=1) for Xa, _ in aug])
            m = clone(base).fit(X, t)
            cache_h[key] = {(bb, ll): m.predict(XB[bb][ix][:, g]) for (bb, ll), ix in all_idx.items()}
        return cache_h[key][(b, lag)]

    def online_map(g0, b):
        if (g0, b) not in cache_map:
            s0 = XB_imp[b][:, g0].mean(axis=1)
            cache_map[(g0, b)] = online_linear_map(yB[b], s0, c2["mapping"]["min_points"], c2["mapping"]["min_sd_ugm3"])
        return cache_map[(g0, b)]

    def ideal(g, b):
        if (g, b) not in cache_ideal:
            kf = KFold(n_splits=cfg["method"]["oof_folds"], shuffle=True, random_state=seed)
            oof = np.empty_like(yB[b])
            for tr, te in kf.split(XB[b]):
                oof[te] = clone(base).fit(XB[b][tr][:, g], yB[b][tr]).predict(XB[b][te][:, g])
            cache_ideal[(g, b)] = oof
        return cache_ideal[(g, b)]

    records, scatter = [], []
    for b in Bs:
        n = len(yB[b])
        a_map = {}
        for protocol, lag in lags_by_B[b].items():
            idx = lag_index(n, lag)
            y_eval = yB[b][idx]
            for scheme, runs in runs_by_scheme.items():
                for k, groups in enumerate(runs):
                    g0, others = groups[0], groups[1:]
                    a, bb = online_map(g0, b)
                    est = {m: [] for m in ("raw", "before", "paper", "paper_aug", "direct", "mt", "mt_aug",
                                           "mt_identity", "ideal")}
                    r_e = yB[b] - pred(g0, b)
                    for g in others:
                        before = pred(g, b)[idx]
                        fb = lr_before(g, b)[idx]
                        est["raw"].append(XB_imp[b][idx][:, g].mean(axis=1))
                        est["before"].append(before)
                        est["paper"].append(before + calib(g, g0, b, False, lag))
                        est["paper_aug"].append(before + calib(g, g0, b, True, lag))
                        est["direct"].append(before + r_e)
                        est["mt"].append(apply_map(a, bb, harmoniser(g, g0, False, b, lag), fb))
                        est["mt_aug"].append(apply_map(a, bb, harmoniser(g, g0, True, b, lag), fb))
                        est["mt_identity"].append(apply_map(a, bb, XB_imp[b][idx][:, g].mean(axis=1), fb))
                        est["ideal"].append(ideal(g, b)[idx])
                    for method, arr in est.items():
                        m = group_metrics(y_eval, np.array(arr), min_mean)
                        records.append(dict(A=A, B=b, model=model_name, scheme=scheme, run=k, protocol=protocol,
                                            lag=lag, method=method, n=n, **m))
                    if k == 0 and scheme == "R":
                        for gi in range(len(others)):
                            scatter.append(pd.DataFrame(dict(
                                A=A, B=b, model=model_name, protocol=protocol, group=gi + 2, ref=y_eval,
                                **{mm: est[mm][gi] for mm in ("before", "paper", "paper_aug", "direct", "mt", "mt_aug",
                                                             "mt_identity")})))
    timing = dict(A=A, model=model_name, seconds=time.perf_counter() - t_start, n_fits=env.n_fits,
                  map_ready_pct={b: float(np.mean(~np.isnan(online_map(runs_by_scheme["R"][0][0], b)[0])) * 100) for b in Bs})
    return records, pd.concat(scatter) if scatter else pd.DataFrame(), timing


def protocol_lags(cfg, data):
    out = {}
    for b, (_, y) in data.items():
        out[b] = {name: (len(y) // 2 if v == "half" else int(v)) for name, v in cfg["phase2"]["protocols"].items()}
    return out


def make_groupings(cfg, schemes, n_runs):
    """Same seeds as Phase 1 (scheme k uses seed + k), so the groupings are identical to Phase 1.
    The first r groupings of a scheme are the same whatever n_runs is, so subsets are nested."""
    n_sensors = len(cfg["data"]["sensors"])
    all_schemes = list(cfg["sampling"]["schemes"])
    return {s: make_runs(s, n_runs, n_sensors, cfg["sampling"]["schemes"][s]["n_groups"],
                         cfg["sampling"]["schemes"][s]["group_size"], cfg["seed"] + all_schemes.index(s))
            for s in schemes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config()
    data = load_data(cfg)
    schemes = cfg["phase2"]["schemes"]
    runs_cfg = cfg["phase2"]["n_runs_by_model"]
    lags = protocol_lags(cfg, data)

    tasks = list(itertools.product(cfg["data"]["aerosols"], cfg["method"]["models"]))
    tasks.sort(key=lambda t: -runs_cfg[t[1]] * {"LR": 1, "GBR": 30, "RF": 100}[t[1]])   # slowest first
    t0 = time.time()
    out = Parallel(n_jobs=args.jobs, verbose=10)(
        delayed(run_task)(A, m, data, make_groupings(cfg, schemes, 3 if args.quick else runs_cfg[m]), cfg, lags)
        for A, m in tasks)
    print(f"Total time: {time.time() - t0:.0f} s")

    tag = "_quick" if args.quick else ""
    tdir = p(cfg["output"]["phase2_tables_dir"]); tdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r for o in out for r in o[0]]).to_csv(tdir / f"runs_long{tag}.csv.gz", index=False)
    pd.concat([o[1] for o in out]).to_csv(tdir / f"scatter_run0{tag}.csv.gz", index=False)
    tm = pd.DataFrame([{k: v for k, v in o[2].items() if k != "map_ready_pct"} for o in out])
    tm.to_csv(tdir / f"timing{tag}.csv", index=False)
    ready = pd.DataFrame([dict(A=o[2]["A"], model=o[2]["model"], B=b, map_ready_pct=v)
                          for o in out for b, v in o[2]["map_ready_pct"].items()])
    ready.to_csv(tdir / f"map_ready{tag}.csv", index=False)
    print("Saved results to", tdir)


if __name__ == "__main__":
    main()
