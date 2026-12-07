"""The three regressors used by the paper: Linear Regression, Random Forest, Gradient Boosting."""
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression


def make_model(name: str, cfg: dict, seed: int):
    if name == "LR":
        return LinearRegression()
    if name == "RF":
        return RandomForestRegressor(random_state=seed, n_jobs=1, **cfg["method"]["rf"])
    if name == "GBR":
        return GradientBoostingRegressor(random_state=seed, **cfg["method"]["gbr"])
    raise ValueError(name)
