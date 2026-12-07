"""Evaluation metrics of the paper (Section 2.6).

r2   : coefficient of determination of the monitor-vs-reference relationship. The paper does not
       give a formula; as is standard in sensor-evaluation studies (EPA, 2021) we use the squared
       Pearson correlation. We also report R2 = 1 - SSE/SST, which, unlike r2, penalises bias.
RMSE : Eq. (6). Computed per group and then averaged over groups, as described in Section 2.5.
CV   : Eq. (7). Standard deviation / mean of the groups' estimates at each timestamp, averaged over
       timestamps. Timestamps whose mean is below a small threshold are skipped because the ratio
       is undefined (division by ~0) at zero concentration.
"""
import numpy as np


def pearson_r2(y_true, y_pred) -> float:
    if np.std(y_pred) == 0 or np.std(y_true) == 0:
        return 0.0
    return float(np.corrcoef(y_true, y_pred)[0, 1] ** 2)


def r2_score_sse(y_true, y_pred) -> float:
    sst = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - np.sum((y_true - y_pred) ** 2) / sst)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def cv_percent(preds: np.ndarray, min_mean: float = 1.0) -> float:
    """preds: array (n_groups, n_timestamps). Returns the mean CV (%) across timestamps."""
    if preds.shape[0] < 2:
        return 0.0                       # a single group has zero spread (noted in the paper)
    mu = preds.mean(axis=0)
    sd = preds.std(axis=0, ddof=0)
    ok = mu > min_mean
    return float(np.mean(sd[ok] / mu[ok]) * 100) if ok.any() else float("nan")


def group_metrics(y_true: np.ndarray, preds: np.ndarray, min_mean: float) -> dict:
    """Average r2/R2/RMSE over groups + one CV across groups (paper Section 2.5)."""
    return {
        "r2": float(np.mean([pearson_r2(y_true, p) for p in preds])),
        "R2": float(np.mean([r2_score_sse(y_true, p) for p in preds])),
        "rmse": float(np.mean([rmse(y_true, p) for p in preds])),
        "cv": cv_percent(preds, min_mean),
    }
