"""Exact $O(N \\log N)$ Influence Functions (IF) & Recentered Influence Functions (RIF).

Covers:
1. Bivariate Rank-Dependent Concentration Indices (`CI`, `GC`, `MC`, `Wagstaff`,
   `Erreygers`, `Extended`, `Symmetric`) and Univariate `Gini` / `S-Gini` via the
   exact discrete-tie Gâteaux derivative of tie-integrated rank functionals
   (extending Heckley, Gerdtham & Kjellsson 2016 and Osier 2009).
2. Generalized Entropy `GE(alpha)` (`MLD`, `Theil`, general `alpha`) and `Atkinson(epsilon)`
   via Woodruff (1971) / Biewen & Jenkins (2005) linearization.
3. Concentration and Lorenz curve ordinates `L(p)` / `GL(p)` / `AL(p)` via
   Binder & Kovačević (1995, 1997) / Jann (2016).
"""

from __future__ import annotations

import numpy as np

from esther_ineq.core.ranks import (
    FractionalRankResult,
    compute_fractional_ranks,
    evaluate_tie_integrated_weights,
)


def influence_rank_functional_raw(
    h: np.ndarray,
    weights: np.ndarray,
    ranks: FractionalRankResult,
    scheme: str = "standard",
    param: float = 2.0,
) -> tuple[float, np.ndarray]:
    """Compute generalized rank functional `J = E_w[h * k_bar]` and its exact IF `psi_i`.

    For `"standard"` (or `param=2`), `J = GC = 2 * Cov_w(h, R)` (Absolute / Generalized CI).
    Satisfies `sum(w_i * psi_i) / sum(w_i) == 0` identically for any tie structure.
    """
    h_arr = np.asarray(h, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w_arr))
    w_norm = w_arr / w_sum

    _, group_k_bar, k_low, k_high = evaluate_tie_integrated_weights(
        ranks, scheme=scheme, param=param
    )
    k_groups = ranks.n_groups
    p_m = ranks.group_share
    g_idx = ranks.group_idx

    s_m = np.bincount(g_idx, weights=w_norm * h_arr, minlength=k_groups).astype(np.float64)
    h_bar_m = np.where(p_m > 0.0, s_m / np.maximum(p_m, 1e-18), 0.0)

    J_est = float(np.sum(s_m * group_k_bar))

    # Constant offset: C_0 = - sum_m h_bar_m * (k_high_m * F_m - k_low_m * F_{m-1})
    c_0 = -float(np.sum(h_bar_m * (k_high * ranks.f_high - k_low * ranks.f_low)))

    # Reverse cumulative tail sum: tail_k = sum_{m = k + 1}^{K - 1} h_bar_m * (k_high_m - k_low_m)
    term_m = h_bar_m * (k_high - k_low)
    rev_cum = np.cumsum(term_m[::-1])[::-1]
    tail_group = np.zeros(k_groups, dtype=np.float64)
    if k_groups > 1:
        tail_group[:-1] = rev_cum[1:]

    # Group baseline + individual within-tie residual
    group_base = c_0 + h_bar_m * k_high + tail_group
    psi = group_base[g_idx] + (h_arr - h_bar_m[g_idx]) * group_k_bar[g_idx]
    return J_est, psi


def influence_concentration_index(
    h: np.ndarray,
    rank_values: np.ndarray,
    weights: np.ndarray | None = None,
    method: str = "standard",
    bounds: tuple[float, float] | None = None,
    v: float = 2.0,
    beta: float = 2.0,
    rank_order: str = "asc",
    strata_for_ridit: np.ndarray | None = None,
) -> tuple[float, np.ndarray, FractionalRankResult]:
    """Compute any rank-dependent concentration index and its exact observation-level IF.

    Supported `method` values:
    - `"standard"` / `"ci"` / `"rci"`: Standard Relative CI = `J / mu`
    - `"generalized"` / `"gc"` / `"aci"`: Generalized (Absolute) CI = `J`
    - `"modified"` / `"mc"`: Modified CI = `J / (mu - a_min)`
    - `"wagstaff"` / `"w"`: Wagstaff Normalized CI = `(b - a) * J / ((b - mu) * (mu - a))`
    - `"erreygers"` / `"e"`: Erreygers Corrected CI = `4 * J / (b - a)`
    - `"extended"`: Extended CI (`v > 1`; normalized by `mu`, or by `bounds` if bounded variant passed)
    - `"extended_generalized"`: Generalized Extended CI (`v > 1`)
    - `"extended_erreygers"`: Bounded Erreygers-type Extended CI (`v > 1`)
    - `"extended_wagstaff"`: Bounded Wagstaff-type Extended CI (`v > 1`)
    - `"symmetric"`: Bounded Symmetric CI (`beta > 1`, Erreygers, Clarke & Van Ourti 2012)
    - `"symmetric_relative"`: Relative Symmetric CI (`beta > 1`, `GS / mu`)
    - `"symmetric_generalized"`: Generalized Symmetric CI (`beta > 1`)
    """
    h_arr = np.asarray(h, dtype=np.float64)
    n = h_arr.shape[0]
    w_arr = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w_arr))
    w_norm = w_arr / w_sum

    ranks = compute_fractional_ranks(
        rank_values, weights=w_arr, rank_order=rank_order, strata_for_ridit=strata_for_ridit
    )

    m = method.lower().strip()
    aliases = {
        "ci": "standard",
        "rci": "standard",
        "relative": "standard",
        "gc": "generalized",
        "aci": "generalized",
        "absolute": "generalized",
        "mc": "modified",
        "w": "wagstaff",
        "ciw": "wagstaff",
        "e": "erreygers",
        "cie": "erreygers",
        "cic": "erreygers",
    }
    m = aliases.get(m, m)

    if m.startswith("extended"):
        scheme = "extended"
        param = v
    elif m.startswith("symmetric"):
        scheme = "symmetric"
        param = beta
    else:
        scheme = "standard"
        param = 2.0

    J, if_J = influence_rank_functional_raw(h_arr, w_arr, ranks, scheme=scheme, param=param)
    mu = float(np.sum(w_norm * h_arr))
    if_mu = h_arr - mu

    #Determine scaling function omega(mu) and derivative omega'(mu) such that I = omega(mu) * J
    if m in {"standard", "extended", "symmetric_relative"}:
        if abs(mu) < 1e-15:
            raise ValueError(
                f"Mean of outcome is zero ({mu:.3e}); relative `{method}` index is undefined. "
                "Use `method='generalized'` or `method='erreygers'`."
            )
        omega = 1.0 / mu
        d_omega = -1.0 / (mu * mu)
    elif m in {"generalized", "extended_generalized", "symmetric_generalized"}:
        omega = 1.0
        d_omega = 0.0
    elif m == "modified":
        a_min = 0.0 if bounds is None else float(bounds[0])
        denom = mu - a_min
        if abs(denom) < 1e-15:
            raise ValueError("Mean equals lower bound `a_min`; Modified CI is undefined.")
        omega = 1.0 / denom
        d_omega = -1.0 / (denom * denom)
    elif m in {"erreygers", "symmetric"}:
        a_min, b_max = (0.0, 1.0) if bounds is None else (float(bounds[0]), float(bounds[1]))
        if b_max <= a_min:
            raise ValueError(f"Upper bound must exceed lower bound, got bounds={bounds}.")
        _validate_within_bounds(h_arr, a_min, b_max, m)
        omega = 4.0 / (b_max - a_min)
        d_omega = 0.0
    elif m == "extended_erreygers":
        a_min, b_max = (0.0, 1.0) if bounds is None else (float(bounds[0]), float(bounds[1]))
        if b_max <= a_min:
            raise ValueError(f"Upper bound must exceed lower bound, got bounds={bounds}.")
        _validate_within_bounds(h_arr, a_min, b_max, m)
        # Max value of J on [a, b] for Extended CI occurs when top (1 - p*) has b and bottom p* has a,
        # where 1 - v*(1 - p*)^(v-1) = 0 => 1 - p* = v^(-1/(v-1)), max J = (b - a) * (v - 1) * v^(-v/(v-1)).
        c_v = (v - 1.0) * np.power(v, -v / (v - 1.0))
        omega = 1.0 / ((b_max - a_min) * c_v)
        d_omega = 0.0
    elif m in {"wagstaff", "extended_wagstaff"}:
        a_min, b_max = (0.0, 1.0) if bounds is None else (float(bounds[0]), float(bounds[1]))
        if b_max <= a_min:
            raise ValueError(f"Upper bound must exceed lower bound, got bounds={bounds}.")
        _validate_within_bounds(h_arr, a_min, b_max, m)
        if m == "wagstaff":
            denom = (b_max - mu) * (mu - a_min)
            if denom <= 1e-15:
                raise ValueError(
                    f"Outcome mean ({mu:.6g}) is at boundary [{a_min}, {b_max}]; Wagstaff CI is undefined."
                )
            omega = (b_max - a_min) / denom
            # d/dmu [(b - a) / ((b - mu)(mu - a))] = -(b - a)*(b + a - 2*mu) / denom^2
            d_omega = -(b_max - a_min) * (b_max + a_min - 2.0 * mu) / (denom * denom)
        else:
            # Extended Wagstaff normalization (Erreygers, Clarke & Van Ourti 2012):
            # Divide J by (b - a) * [((b - mu)/(b - a)) * (1 - ((b - mu)/(b - a))^(v - 1))]
            q = (b_max - mu) / (b_max - a_min)  # shortfall share in (0, 1)
            if q <= 1e-15 or q >= 1.0 - 1e-15:
                raise ValueError("Outcome mean is at boundary; Extended Wagstaff CI is undefined.")
            g_q = (b_max - a_min) * q * (1.0 - np.power(q, v - 1.0))
            dg_dmu = -(1.0 - v * np.power(q, v - 1.0))
            omega = 1.0 / g_q
            d_omega = -dg_dmu / (g_q * g_q)
    else:
        raise ValueError(
            f"Unsupported concentration index method `{method}`. "
            "Choose from `'standard'`, `'generalized'`, `'modified'`, `'wagstaff'`, "
            "`'erreygers'`, `'extended'`, `'extended_erreygers'`, `'extended_wagstaff'`, "
            "`'symmetric'`, `'symmetric_relative'`, `'symmetric_generalized'`."
        )

    est = float(omega * J)
    psi = d_omega * J * if_mu + omega * if_J
    return est, psi, ranks


def _validate_within_bounds(h: np.ndarray, a_min: float, b_max: float, method_name: str) -> None:
    tol = 1e-9 * max(1.0, abs(b_max - a_min))
    if np.any(h < a_min - tol) or np.any(h > b_max + tol):
        actual_min, actual_max = float(np.min(h)), float(np.max(h))
        raise ValueError(
            f"Outcome values [{actual_min:.4g}, {actual_max:.4g}] exceed specified `bounds=({a_min}, {b_max})` "
            f"required for `{method_name}`."
        )


def influence_generalized_entropy(
    y: np.ndarray,
    weights: np.ndarray | None = None,
    alpha: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Compute Generalized Entropy `GE(alpha)` and Woodruff/Biewen-Jenkins (2005) IF.

    - `alpha = 0`: Mean Log Deviation (MLD / Theil L)
    - `alpha = 1`: Theil T Index
    - `alpha = 2`: Half squared Coefficient of Variation (`0.5 * CV^2`)
    """
    y_arr = np.asarray(y, dtype=np.float64)
    n = y_arr.shape[0]
    w_arr = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_norm = w_arr / np.sum(w_arr)

    if alpha != 2.0 and np.any(y_arr <= 0):
        if np.isclose(alpha, 0.0) or np.isclose(alpha, 1.0) or alpha < 0:
            raise ValueError(
                f"Generalized Entropy GE({alpha}) requires strictly positive values (`y > 0`)."
            )

    mu = float(np.sum(w_norm * y_arr))
    if mu <= 0:
        raise ValueError("Mean of `y` must be strictly positive for Generalized Entropy.")

    ratio = y_arr / mu
    if np.isclose(alpha, 0.0):
        log_y = np.log(y_arr)
        m_log = float(np.sum(w_norm * log_y))
        ge = float(np.log(mu) - m_log)
        psi = (y_arr - mu) / mu - (log_y - m_log)
    elif np.isclose(alpha, 1.0):
        y_log_y = y_arr * np.log(np.maximum(y_arr, 1e-300))
        m_ylog = float(np.sum(w_norm * y_log_y))
        ge = float(m_ylog / mu - np.log(mu))
        # g(m1, m2) = m2 / m1 - ln(m1), where m1 = E[y], m2 = E[y ln y]
        # dg/dm1 = -m2 / m1^2 - 1 / m1; dg/dm2 = 1 / m1
        dg_dm1 = -m_ylog / (mu * mu) - 1.0 / mu
        dg_dm2 = 1.0 / mu
        psi = dg_dm1 * (y_arr - mu) + dg_dm2 * (y_log_y - m_ylog)
    else:
        y_pow = np.power(y_arr, alpha)
        m_pow = float(np.sum(w_norm * y_pow))
        c = 1.0 / (alpha * (alpha - 1.0))
        ge = float(c * (m_pow / (mu**alpha) - 1.0))
        dg_dm1 = c * (-alpha) * m_pow / (mu ** (alpha + 1.0))
        dg_dmp = c / (mu**alpha)
        psi = dg_dm1 * (y_arr - mu) + dg_dmp * (y_pow - m_pow)
    return ge, psi


def influence_atkinson(
    y: np.ndarray,
    weights: np.ndarray | None = None,
    epsilon: float = 1.0,
) -> tuple[float, np.ndarray, float]:
    """Compute Atkinson Index `A(epsilon)`, observation-level IF, and EDE `Y_ede`."""
    if epsilon < 0:
        raise ValueError(f"Atkinson inequality aversion `epsilon` must be >= 0, got {epsilon}.")
    y_arr = np.asarray(y, dtype=np.float64)
    if np.any(y_arr <= 0):
        raise ValueError("Atkinson index requires strictly positive outcome values (`y > 0`).")

    n = y_arr.shape[0]
    w_arr = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_norm = w_arr / np.sum(w_arr)
    mu = float(np.sum(w_norm * y_arr))

    if np.isclose(epsilon, 0.0):
        return 0.0, np.zeros(n, dtype=np.float64), mu

    if np.isclose(epsilon, 1.0):
        log_y = np.log(y_arr)
        m_log = float(np.sum(w_norm * log_y))
        ede = float(np.exp(m_log))
        atk = float(1.0 - ede / mu)
        # A = 1 - exp(m_log) / mu => dA/dmu = exp(m_log)/mu^2, dA/dm_log = -exp(m_log)/mu
        psi = (ede / (mu * mu)) * (y_arr - mu) - (ede / mu) * (log_y - m_log)
    else:
        gamma = 1.0 - epsilon
        y_pow = np.power(y_arr, gamma)
        m_pow = float(np.sum(w_norm * y_pow))
        ede = float(np.power(m_pow, 1.0 / gamma))
        atk = float(1.0 - ede / mu)
        # d(ede)/dm_pow = (1/gamma) * m_pow^(1/gamma - 1) = ede / (gamma * m_pow)
        da_dmu = ede / (mu * mu)
        da_dmp = -(ede / mu) / (gamma * m_pow)
        psi = da_dmu * (y_arr - mu) + da_dmp * (y_pow - m_pow)

    return atk, psi, ede


def influence_curve_ordinates(
    h: np.ndarray,
    rank_values: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    grid: np.ndarray | None = None,
    curve_type: str = "relative",
    rank_order: str = "asc",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Lorenz or Concentration Curve ordinates and Binder-Kovačević / Jann (2016) IFs.

    Parameters
    ----------
    h : np.ndarray, shape (n,)
        Health or resource variable cumulated on the vertical axis.
    rank_values : np.ndarray, optional
        Socioeconomic ranking variable. If None, defaults to `h` (univariate Lorenz curve).
    weights : np.ndarray, optional
        Sampling weights.
    grid : np.ndarray, optional
        Evaluation grid `p in [0, 1]`. Defaults to 21 ventiles `np.linspace(0, 1, 21)`.
    curve_type : {"relative", "generalized", "absolute"}
        - `"relative"`: `L(p)` in `[0, 1]` (cumulative share of `h`)
        - `"generalized"`: `GL(p) = mu * L(p)`
        - `"absolute"`: `AL(p) = mu * (L(p) - p)` (concentration / Lorenz gap scaled by mean)

    Returns
    -------
    p_grid : np.ndarray, shape (G,)
    ordinates : np.ndarray, shape (G,)
    psi_matrix : np.ndarray, shape (n, G)
        Observation-level Influence Functions for all grid points simultaneously.
    """
    h_arr = np.asarray(h, dtype=np.float64)
    n = h_arr.shape[0]
    w_arr = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_norm = w_arr / np.sum(w_arr)
    mu = float(np.sum(w_norm * h_arr))

    r_vals = h_arr if rank_values is None else np.asarray(rank_values, dtype=np.float64)
    ranks = compute_fractional_ranks(r_vals, weights=w_arr, rank_order=rank_order)

    p_grid = np.linspace(0.0, 1.0, 21) if grid is None else np.asarray(grid, dtype=np.float64)
    if np.any((p_grid < 0.0) | (p_grid > 1.0)):
        raise ValueError("Curve evaluation `grid` points must lie in `[0, 1]`.")

    ctype = curve_type.lower().strip()
    if ctype == "relative" and abs(mu) < 1e-15:
        raise ValueError("Mean of `h` is zero; relative curve ordinates are undefined.")

    # Average `h` within ties of the ranking variable (Jann 2016 piecewise-linear interpolation)
    k_groups = ranks.n_groups
    p_m = ranks.group_share
    g_idx = ranks.group_idx
    s_m = np.bincount(g_idx, weights=w_norm * h_arr, minlength=k_groups).astype(np.float64)
    h_bar_m = np.where(p_m > 0.0, s_m / np.maximum(p_m, 1e-18), 0.0)

    cum_s_high = np.cumsum(s_m)
    cum_s_low = np.empty_like(cum_s_high)
    cum_s_low[0] = 0.0
    if k_groups > 1:
        cum_s_low[1:] = cum_s_high[:-1]

    g_len = p_grid.shape[0]
    gl_ord = np.zeros(g_len, dtype=np.float64)
    psi_gl = np.zeros((n, g_len), dtype=np.float64)

    for j, p in enumerate(p_grid):
        if p <= 0.0:
            gl_ord[j] = 0.0
            continue
        if p >= 1.0:
            gl_ord[j] = mu
            psi_gl[:, j] = h_arr - mu
            continue

        # Locate tie group m* such that F_{m*-1} < p <= F_{m*}
        m_star = int(np.searchsorted(ranks.f_high, p, side="left"))
        m_star = min(m_star, k_groups - 1)
        frac = (p - ranks.f_low[m_star]) / max(p_m[m_star], 1e-18)
        frac = float(np.clip(frac, 0.0, 1.0))

        gl_p = float(cum_s_low[m_star] + frac * s_m[m_star])
        gl_ord[j] = gl_p
        if rank_values is not None and p_m[m_star] < 0.02 and n >= 30:
            # Jann (2016, Stata Journal 16(4), Sec. 2.3): for bivariate concentration curves with a
            # continuous ranking variable, estimate E[H | F_Y(Y) = p] over a local rank neighborhood
            # rather than a noisy single observation at Y = q_p.
            bw = max(0.025, 0.5 * (n ** (-1.0 / 3.0)))
            win = np.abs(ranks.ridit - p) <= bw
            if np.any(win) and np.sum(w_norm[win]) > 0.0:
                h_q = float(np.sum(w_norm[win] * h_arr[win]) / np.sum(w_norm[win]))
            else:
                h_q = float(h_bar_m[m_star])
        else:
            h_q = float(h_bar_m[m_star])

        # Exact Binder-Kovačević (1995) / Jann (2016) IF for Generalized Concentration ordinate GL(p):
        # Indicators: full weight 1 for groups < m_star, fractional weight `frac` for group == m_star
        ind_below = (g_idx < m_star).astype(np.float64) + frac * (g_idx == m_star).astype(np.float64)
        psi_gl[:, j] = (h_arr - h_q) * ind_below + p * h_q - gl_p

    if ctype == "generalized":
        return p_grid, gl_ord, psi_gl
    if ctype == "absolute":
        al_ord = gl_ord - p_grid * mu
        psi_al = psi_gl - np.outer(h_arr - mu, p_grid)
        return p_grid, al_ord, psi_al
    if ctype == "relative":
        rel_ord = gl_ord / mu
        rel_ord[p_grid <= 0.0] = 0.0
        rel_ord[p_grid >= 1.0] = 1.0
        # Quotient rule: IF(GL(p) / mu) = (psi_gl - L(p) * (h - mu)) / mu
        psi_rel = (psi_gl - np.outer(h_arr - mu, rel_ord)) / mu
        psi_rel[:, p_grid <= 0.0] = 0.0
        psi_rel[:, p_grid >= 1.0] = 0.0
        return p_grid, rel_ord, psi_rel

    raise ValueError(
        f"Unsupported `curve_type={curve_type!r}`. Choose `'relative'`, `'generalized'`, or `'absolute'`."
    )


def compute_rif(estimate: float, influence_values: np.ndarray) -> np.ndarray:
    """Construct Recentered Influence Function `RIF_i = estimate + IF_i`."""
    return float(estimate) + np.asarray(influence_values, dtype=np.float64)
