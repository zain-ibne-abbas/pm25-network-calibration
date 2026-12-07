"""Preprocessing used by the paper (Section 2.3.1): MICE imputation + min-max normalisation.

Both transformers are fitted on the known environment (Aerosol A) only and then applied
unchanged to the unknown environment (Aerosol B), so no information from B leaks into training.
"""
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (activates IterativeImputer)
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import MinMaxScaler


class Preprocessor:
    def __init__(self, max_iter: int = 10, seed: int = 0):
        # IterativeImputer is scikit-learn's implementation of MICE (van Buuren & Groothuis-Oudshoorn, 2011)
        self.imputer = IterativeImputer(max_iter=max_iter, random_state=seed)
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.n_imputed_fit = 0

    def fit(self, X: np.ndarray) -> "Preprocessor":
        self.n_imputed_fit = int(np.isnan(X).sum())
        Xi = self.imputer.fit_transform(X)
        self.scaler.fit(Xi)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        # values of Aerosol B can fall outside [0, 1] when B is more concentrated than A: that is expected
        return self.scaler.transform(self.imputer.transform(X))
