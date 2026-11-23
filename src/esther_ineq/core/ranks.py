"""Weighted fractional ranks (Ridit scores) and tie-exact rank weight kernels.

Implements Van Ourti (2004) / O'Donnell et al. (2016) midpoint fractional ranks and
interval-integrated weights across tied socioeconomic groups so all rank-dependent
indices are 100% invariant to input row ordering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FractionalRankResult:
    """Computed weighted fractional ranks and unique tie-group cumulative bounds."""

    ridit: np.ndarray  # shape (n,): R_i = F_{k-1} + 0.5 * p_k in (0, 1)
    f_low: np.ndarray  # shape (K,): lower cumulative share F_{k-1} of each unique rank group
    f_high: np.ndarray  # shape (K,): upper cumulative share F_k of each unique rank group
    group_share: np.ndarray  # shape (K,): weighted population share p_k = F_k - F_{k-1}
    group_idx: np.ndarray  # shape (n,): integer tie-group index in {0, ..., K-1} for each obs
    n_groups: int  # K: number of distinct rank values
    rank_order: str  # "asc" (poorest->richest) or "desc" (richest->poorest)


def compute_fractional_ranks(
    rank_values: np.ndarray,
    weights: np.ndarray | None = None,
    rank_order: str = "asc",
    strata_for_ridit: np.ndarray | None = None,
) -> FractionalRankResult:
    """Compute weighted midpoint fractional ranks (Ridit scores) with exact tie handling.

    Parameters
    ----------
    rank_values : np.ndarray, shape (n,)
        Socioeconomic ranking variable (continuous or ordinal/categorical numeric codes).
    weights : np.ndarray, optional
        Non-negative sampling or population weights. Defaults to equal weights.
    rank_order : {"asc", "desc"}, default "asc"
        - `"asc"`: 0 = lowest `rank_values` (most disadvantaged) -> 1 = highest (most advantaged),
          following WHO HEAT, World Bank (`conindex`), and Pelotas ICEH conventions.
        - `"desc"`: 0 = highest `rank_values` -> 1 = lowest (Mackenbach European mortality convention).
    strata_for_ridit : np.ndarray, optional
        Optional stratum vector (e.g., age-sex cohorts) within which fractional ranks are
        standardized separately onto `(0, 1)`.
    """
    r_arr = np.asarray(rank_values, dtype=np.float64)
    n = r_arr.shape[0]
    if n == 0:
        raise ValueError("Cannot compute fractional ranks on an empty array.")

    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if np.any(w < 0) or np.sum(w) <= 0:
            raise ValueError("Weights must be non-negative with a strictly positive sum.")

    order_norm = rank_order.lower().strip()
    if order_norm not in {"asc", "desc"}:
        raise ValueError(f"`rank_order` must be `'asc'` or `'desc'`, got `{rank_order}`.")

    if strata_for_ridit is not None:
        s_arr = np.asarray(strata_for_ridit)
        if s_arr.shape[0] != n:
            raise ValueError("`strata_for_ridit` must have the same length as `rank_values`.")
        ridit_out = np.empty(n, dtype=np.float64)
        for sval in np.unique(s_arr):
            mask = s_arr == sval
            if np.sum(w[mask]) > 0:
                sub_res = compute_fractional_ranks(
                    r_arr[mask], weights=w[mask], rank_order=order_norm, strata_for_ridit=None
                )
                ridit_out[mask] = sub_res.ridit
            else:
                ridit_out[mask] = 0.5
        # Re-index on resulting stratum-adjusted ridits for downstream group summaries
        return compute_fractional_ranks(
            ridit_out, weights=w, rank_order="asc", strata_for_ridit=None
        )

    eff_r = r_arr if order_norm == "asc" else -r_arr
    _, group_idx = np.unique(eff_r, return_inverse=True)
    k_groups = int(group_idx.max()) + 1

    w_sum = float(np.sum(w))
    group_w = np.bincount(group_idx, weights=w, minlength=k_groups).astype(np.float64)
    group_share = group_w / w_sum

    f_high = np.cumsum(group_share)
    # Enforce exact boundary 1.0 against floating-point drift
    f_high[-1] = 1.0
    f_low = np.empty_like(f_high)
    f_low[0] = 0.0
    if k_groups > 1:
        f_low[1:] = f_high[:-1]

    group_ridit = f_low + 0.5 * group_share
    ridit = group_ridit[group_idx]

    return FractionalRankResult(
        ridit=ridit,
        f_low=f_low,
        f_high=f_high,
        group_share=group_share,
        group_idx=group_idx,
        n_groups=k_groups,
        rank_order=order_norm,
    )


def antiderivative_standard(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(K(u), k(u))` for standard concentration functional `2 * Cov(h, R)`.

    Here `k(u) = 2u - 1` and `K(u) = u^2 - u` (satisfying `K(0) = K(1) = 0`).
    """
    K_u = u * u - u
    k_u = 2.0 * u - 1.0
    return K_u, k_u


def antiderivative_extended(u: np.ndarray, v: float) -> tuple[np.ndarray, np.ndarray]:
    """Return `(K(u), k(u))` for Extended Concentration functional with aversion `v > 1`.

    On continuous `u in [0, 1]`, the Generalized Extended Concentration Index integrates
    `h(u) * [1 - v * (1 - u)^(v - 1)] du`. Note that at `v = 2`, `1 - 2(1 - u) = 2u - 1`,
    matching `antiderivative_standard` identically.
    """
    if v <= 1.0:
        raise ValueError(f"Extended inequality aversion parameter `v` must exceed 1, got {v}.")
    one_minus_u = np.clip(1.0 - u, 0.0, 1.0)
    K_u = u - 1.0 + np.power(one_minus_u, v)
    k_u = 1.0 - v * np.power(one_minus_u, v - 1.0)
    return K_u, k_u


def antiderivative_symmetric(u: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Return `(K(u), k(u))` for Symmetric Concentration functional (Erreygers et al., 2012).

    Matches Stata `conindex` (`2^(beta - 2) * |u - 0.5|^beta - 0.25`) to machine precision:
    - `K(0) = K(1) = 0`, `K(0.5) = -0.25` for all `beta > 1`
    - At `beta = 2`, `K(u) = (u - 0.5)^2 - 0.25 = u^2 - u` and `k(u) = 2u - 1` identically.
    """
    if beta <= 1.0:
        raise ValueError(f"Symmetric extremity sensitivity `beta` must exceed 1, got {beta}.")
    scale = float(np.power(2.0, beta - 2.0))
    dev = u - 0.5
    abs_dev = np.abs(dev)
    K_u = scale * np.power(abs_dev, beta) - 0.25
    k_u = scale * beta * np.sign(dev) * np.power(abs_dev, beta - 1.0)
    return K_u, k_u


def xtile(
    values: np.ndarray | Any,
    weights: np.ndarray | Any | None = None,
    n_quantiles: int = 5,
    labels: list[Any] | None = None,
) -> np.ndarray | Any:
    """Compute survey-weighted quantile categories matching Stata `xtile ... [pw=w], nq(K)`.

    Tied values of `values` are kept in the same quantile group using cumulative
    weighted shares at each unique sorted value, preserving `NaN`s in place.
    """
    import pandas as pd

    is_series = isinstance(values, pd.Series)
    arr = np.asarray(values, dtype=np.float64)
    if n_quantiles < 2:
        raise ValueError(f"`n_quantiles` must be >= 2, got {n_quantiles}.")

    valid = ~np.isnan(arr)
    if weights is None:
        w = np.ones_like(arr, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        valid = valid & (~np.isnan(w)) & (w > 0.0)

    out_num = np.full(arr.shape[0], np.nan, dtype=np.float64)
    if np.any(valid):
        v_sub = arr[valid]
        w_sub = w[valid]
        uniq_vals, inv_idx = np.unique(v_sub, return_inverse=True)
        grp_w = np.bincount(inv_idx, weights=w_sub, minlength=len(uniq_vals)).astype(np.float64)
        cum_share = np.cumsum(grp_w) / float(np.sum(grp_w))
        cutpoints = np.arange(1, n_quantiles + 1, dtype=np.float64) / float(n_quantiles)
        cutpoints[-1] = 1.0 + 1e-12
        grp_q = np.searchsorted(cutpoints, cum_share, side="left") + 1
        out_num[valid] = grp_q[inv_idx]

    if labels is not None:
        if len(labels) != n_quantiles:
            raise ValueError(f"`labels` length ({len(labels)}) must match `n_quantiles` ({n_quantiles}).")
        mapped = np.empty(arr.shape[0], dtype=object)
        mapped[:] = None
        for q_int, lbl in enumerate(labels, start=1):
            mapped[out_num == q_int] = lbl
        cat = pd.Categorical(mapped, categories=labels, ordered=True)
        return pd.Series(cat, index=values.index) if is_series else cat

    if is_series:
        if np.all(valid):
            return pd.Series(out_num.astype(np.int64), index=values.index)
        return pd.Series(out_num, index=values.index, dtype="Int64" if False else float)
    return out_num.astype(np.int64) if np.all(valid) else out_num


def evaluate_tie_integrated_weights(
    ranks: FractionalRankResult,
    scheme: str = "standard",
    param: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate tie-integrated group weights `k_bar_m = (K(F_m) - K(F_{m-1})) / p_m`.

    Returns
    -------
    obs_k_bar : np.ndarray, shape (n,)
        Interval-averaged rank weight `k_bar_{g(i)}` for each observation.
    group_k_bar : np.ndarray, shape (K,)
        Interval-averaged rank weight for each unique tie group.
    k_low : np.ndarray, shape (K,)
        Boundary derivative `k(F_{m-1})`.
    k_high : np.ndarray, shape (K,)
        Boundary derivative `k(F_m)`.
    """
    f_low = ranks.f_low
    f_high = ranks.f_high
    p_m = ranks.group_share

    sch = scheme.lower().strip()
    if sch == "standard":
        K_low, k_low = antiderivative_standard(f_low)
        K_high, k_high = antiderivative_standard(f_high)
    elif sch == "extended":
        K_low, k_low = antiderivative_extended(f_low, v=param)
        K_high, k_high = antiderivative_extended(f_high, v=param)
    elif sch == "symmetric":
        K_low, k_low = antiderivative_symmetric(f_low, beta=param)
        K_high, k_high = antiderivative_symmetric(f_high, beta=param)
    else:
        raise ValueError(f"Unknown rank weight scheme `{scheme}`.")

    group_k_bar = np.where(p_m > 0.0, (K_high - K_low) / np.maximum(p_m, 1e-18), 0.5 * (k_low + k_high))
    obs_k_bar = group_k_bar[ranks.group_idx]
    return obs_k_bar, group_k_bar, k_low, k_high
