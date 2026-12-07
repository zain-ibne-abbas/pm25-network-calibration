"""Splitting the low-cost monitors into groups (paper Sections 2.4-2.5).

Group 0 in every returned list is the reference group (the paper's "Group 1"), i.e. the group
that stays next to the reference instrument in the unknown environment.
"""
import numpy as np


def with_replacement(n_sensors: int, n_groups: int, group_size: int, rng: np.random.Generator):
    """'With Data Replacement' (R): each group draws its sensors independently, so the same
    sensor may appear in several groups. Sensors inside one group are always distinct."""
    return [tuple(sorted(rng.choice(n_sensors, size=group_size, replace=False))) for _ in range(n_groups)]


def no_replacement(n_sensors: int, n_groups: int, group_size: int, rng: np.random.Generator):
    """'No Data Replacement' (NR): every sensor is used in at most one group."""
    if n_groups * group_size > n_sensors:
        raise ValueError(f"NR needs {n_groups * group_size} sensors but only {n_sensors} exist")
    perm = rng.permutation(n_sensors)
    return [tuple(sorted(perm[k * group_size:(k + 1) * group_size])) for k in range(n_groups)]


def make_runs(scheme: str, n_runs: int, n_sensors: int, n_groups: int, group_size: int, seed: int):
    rng = np.random.default_rng(seed)
    fn = no_replacement if scheme.startswith("NR") else with_replacement
    return [fn(n_sensors, n_groups, group_size, rng) for _ in range(n_runs)]
