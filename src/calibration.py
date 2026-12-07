"""Core method of Sousan et al. (2025): prediction models + calibration (error) models.

Notation follows the paper. S_i = readings of the sensors in group i, group 0 = reference group.

Known environment (Aerosol A, every group sees the reference):
    Eq. (1)  y_hat_i      = prediction_i(S_i)
    Eq. (2)  r_e          = reference - prediction_0(S_0)
    Eq. (3)  y_hat_err_i  = calibration_i(S_i, r_e)            trained to predict reference - prediction_i(S_i)

Unknown environment (Aerosol B, only the reference group sees the reference):
    Eq. (4)  r_e'         = reference - prediction_0(S_0)
    Eq. (5)  f_i          = prediction_i(S_i) + calibration_i(S_i, r_e')

Implementation decision (not specified in the paper): the errors used to TRAIN the calibration
models are out-of-fold (K-fold cross-validated) residuals of the prediction models. In-sample
residuals of Random Forest / Gradient Boosting are close to zero because these models memorise
their training data, so a calibration model trained on them would learn almost nothing about the
errors the prediction model makes on unseen data.

Prediction models are cached by group composition, because with only 8 sensors many runs reuse
the same groups; calibration models are fitted once and only their outputs are kept. Caching changes
speed and memory only, never results (all fits are seeded).
"""
import time

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold

from models import make_model


class KnownEnvironment:
    """All models trained on one aerosol (A) for one model type, with caching."""

    def __init__(self, XA: np.ndarray, yA: np.ndarray, model_name: str, cfg: dict, seed: int):
        self.XA, self.yA = XA, yA
        self.model_name, self.cfg, self.seed = model_name, cfg, seed
        self.base = make_model(model_name, cfg, seed)
        self.kf = KFold(n_splits=cfg["method"]["oof_folds"], shuffle=True, random_state=seed)
        self._pred, self._oof_err = {}, {}
        self.fit_seconds, self.n_fits = 0.0, 0

    def _fit(self, X, y):
        m = clone(self.base)
        t = time.perf_counter()
        m.fit(X, y)
        self.fit_seconds += time.perf_counter() - t
        self.n_fits += 1
        return m

    # ---- prediction model of a group: Eq. (1) ----
    def prediction(self, g: tuple):
        if g not in self._pred:
            X = self.XA[:, g]
            self._pred[g] = self._fit(X, self.yA)
            oof = np.empty_like(self.yA)
            for tr, te in self.kf.split(X):
                oof[te] = self._fit(X[tr], self.yA[tr]).predict(X[te])
            self._oof_err[g] = self.yA - oof            # error of the prediction model on unseen data
        return self._pred[g]

    def oof_error(self, g: tuple) -> np.ndarray:
        self.prediction(g)
        return self._oof_err[g]

    # ---- calibration model of group g given reference group g0: Eq. (3) ----
    def fit_calibration(self, g: tuple, g0: tuple):
        r_e = self.oof_error(g0)                          # Eq. (2), known environment
        feats = np.column_stack([self.XA[:, g], r_e])
        return self._fit(feats, self.oof_error(g))


class UnknownEnvironments:
    """Applies a KnownEnvironment to one or more unknown environments (B).

    Calibration models are fitted once per (group, reference group), used immediately to predict
    every B, and then discarded: only their predictions are cached. This keeps memory small
    (thousands of Random Forests would otherwise need several GB) and changes no result.
    """

    def __init__(self, env: KnownEnvironment, XB: dict, yB: dict):
        self.env, self.XB, self.yB = env, XB, yB
        self._pred, self._r_e, self._calib = {}, {}, {}

    def pred(self, g, b):                                                # Eq. (1)
        if (g, b) not in self._pred:
            self._pred[(g, b)] = self.env.prediction(g).predict(self.XB[b][:, g])
        return self._pred[(g, b)]

    def r_e_prime(self, g0, b):                                          # Eq. (4)
        if (g0, b) not in self._r_e:
            self._r_e[(g0, b)] = self.yB[b] - self.pred(g0, b)
        return self._r_e[(g0, b)]

    def calib(self, g, g0, b):
        if (g, g0) not in self._calib:
            m = self.env.fit_calibration(g, g0)
            self._calib[(g, g0)] = {bb: m.predict(np.column_stack([self.XB[bb][:, g], self.r_e_prime(g0, bb)]))
                                    for bb in self.XB}
        return self._calib[(g, g0)][b]

    def run(self, groups: list, b):
        """Before/after estimates for groups 2..G (all but the reference group), shape (G-1, n_B)."""
        g0 = groups[0]
        before = np.array([self.pred(g, b) for g in groups[1:]])                       # "Before calibration"
        after = before + np.array([self.calib(g, g0, b) for g in groups[1:]])         # Eq. (5)
        return before, after
