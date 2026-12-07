"""Phase 2 contribution: what the reference group shares with the rest of the network.

Phase 1 reproduced the paper's ADDITIVE error transfer: the reference group shares its live error
r_e'(t) = ref(t) - prediction_1(S_1(t)) and every other group adds a learned function of it.
Phase 2 adds three things.

1. Shift augmentation (Section III-C of the paper). Tree-based calibration models cannot output
   corrections larger than the errors they saw in Aerosol A. We add synthetic "new aerosol" copies
   of A in which every sensor reading is multiplied by a random response gain k (log-uniform) and a
   small per-sensor jitter, while the reference stays the same. Optical sensors respond to a new
   aerosol mainly through a different gain (Fig. 1 of the paper), so the copies imitate that shift.
   Only Aerosol A data are used: nothing from B leaks into training.

2. A concentration-decoupled evaluation (Section III-D). In the paper and in Phase 1 every group
   breathes the same chamber air, so the error shared by the reference group at minute t is the
   error every other group makes at minute t. We shift the stream seen by groups 2..G by a lag, so
   that they meet a different concentration of the same aerosol than the reference group.

3. Mapping transfer (MT, Section III-E). Instead of a value (its error), the reference group shares
   a function: a causal, expanding-window least-squares calibration ref ~ a_t + b_t * s0, where s0 is
   the mean raw reading of its sensors in the new aerosol. Each other group first translates its own
   readings into the reference group's sensor scale with a harmonisation model h_i learned in A
   (identity, LR, RF or GBR), then applies the shared map: f_i(t) = a_t + b_t * h_i(S_i(t)).
   Because a map does not depend on the concentration at which it was estimated, it can be applied
   at a different concentration, which an additive error cannot.
"""
import numpy as np


# ----------------------------------------------------------------------------- augmentation
def augmented_copies(X_raw: np.ndarray, n_copies: int, k_range, jitter_sd: float, seed: int):
    """Return a list of (X_raw_shifted, gain) pairs. Gain k ~ log-uniform(k_range); each sensor
    column is additionally multiplied by (1 + N(0, jitter_sd)), the same within one copy."""
    rng = np.random.default_rng(seed)
    out = []
    lo, hi = np.log(k_range[0]), np.log(k_range[1])
    for _ in range(n_copies):
        k = float(np.exp(rng.uniform(lo, hi)))
        jit = 1.0 + rng.normal(0.0, jitter_sd, size=X_raw.shape[1])
        out.append((X_raw * k * jit, k))
    return out


# ----------------------------------------------------------------------------- mapping transfer
def online_linear_map(ref: np.ndarray, s0: np.ndarray, min_points: int = 10, min_sd: float = 2.0):
    """Causal expanding-window least squares ref ~ a + b * s0.

    At minute t only minutes 0..t are used, so the reference group could compute (a_t, b_t) in real
    time and broadcast them. Returns arrays a, b (NaN while fewer than `min_points` minutes are
    available or the readings have not yet varied by `min_sd` ug/m3, i.e. the slope is unidentifiable).
    """
    n = len(ref)
    a = np.full(n, np.nan)
    b = np.full(n, np.nan)
    sx = sy = sxx = sxy = 0.0
    for t in range(n):
        x, y = float(s0[t]), float(ref[t])
        sx += x; sy += y; sxx += x * x; sxy += x * y
        k = t + 1
        if k < min_points:
            continue
        mx, my = sx / k, sy / k
        vx = sxx / k - mx * mx
        if vx > min_sd ** 2:
            bb = (sxy / k - mx * my) / vx
            a[t], b[t] = my - bb * mx, bb
    return a, b


def apply_map(a: np.ndarray, b: np.ndarray, h: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """f = a + b*h where the map exists; `fallback` (the uncalibrated prediction) before that."""
    est = a + b * h
    return np.where(np.isnan(est), fallback, est)


def lag_index(n: int, lag: int) -> np.ndarray:
    """Row index of the minute that groups 2..G see while the reference group sees minute t.
    A circular shift keeps every minute of B exactly once, so all protocols use the same data."""
    return (np.arange(n) + lag) % n
