"""Complex survey variance & resampling engine for `ESTHER-ineq`.

Implements:
1. Ultimate-Cluster Stratified Taylor Linearization (`vce="if"`) with Finite Population
   Correction (`fpc`), unconditional subpopulation/domain scaling, Design Effect (`DEFF`),
   design degrees of freedom (`#PSUs - #Strata`), and lonely-PSU rules
   (`"remove"`, `"certainty"`, `"centered"`, `"scaled"`, `"error"`).
2. Exact Stata `conindex` legacy replication estimators (`vce="convenient"`, `vce="newey"`).
3. Survey Replicate Weights (`BRR`, `Fay`, `Jackknife` JK1/JKn, `Bootstrap`).
4. Rescaled Complex-Survey PSU Bootstrap (Rao–Wu–Yue, 1992) for multi-step pipelines
   (Horizontal Inequity `HI` standardization, nonlinear Wagstaff decomposition, RIF-Oaxaca).
5. Parametric Truncated Monte Carlo Simulation for non-differentiable grouped summary metrics.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VarianceSummary:
    """Variance, covariance, degrees of freedom, and design effect diagnostics."""

    vcov: np.ndarray  # shape (q, q)
    se: np.ndarray  # shape (q,)
    df: float  # design degrees of freedom (inf if asymptotic normal requested)
    deff: np.ndarray | None
    n_obs: int
    n_strata: int
    n_psu: int
    lonely_psu_count: int
    vce_method: str


def ultimate_cluster_variance(
    psi: np.ndarray,
    weights: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    psu: np.ndarray | None = None,
    fpc: np.ndarray | None = None,
    domain_mask: np.ndarray | None = None,
    lonely_psu: str = "remove",
    finite_sample_adj: bool = True,
) -> VarianceSummary:
    """Compute complex-survey Ultimate-Cluster Taylor variance of `mean_w(psi)`.

    Recall that if an estimator satisfies `hat_theta - theta ≈ sum(w_i * psi_i) / sum(w_i)`
    with `sum(w_i * psi_i) == 0` at the sample estimate, then `e_{i} = (w_i / W) * psi_i`
    is the linearized score total contribution of observation `i`.

    For an unconditional subpopulation/domain `D` (`domain_mask`), the domain mean of
    subpopulation IFs `psi^{(D)}_i` has full-sample score contribution
    `e_i = I(i in D) * (w_i / W_D) * psi^{(D)}_i`, preserving all strata and PSUs
    (including PSUs with zero domain members!) in the variance and degrees of freedom.
    """
    psi_arr = np.asarray(psi, dtype=np.float64)
    if psi_arr.ndim == 1:
        psi_mat = psi_arr[:, None]
    elif psi_arr.ndim == 2:
        psi_mat = psi_arr
    else:
        raise ValueError(f"`psi` must be 1D or 2D, got shape {psi_arr.shape}.")

    n, q = psi_mat.shape
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    if domain_mask is not None:
        d_mask = np.asarray(domain_mask, dtype=bool)
        if d_mask.shape[0] != n:
            raise ValueError("`domain_mask` length must match full sample size `n`.")
        w_eff = np.where(d_mask, w, 0.0)
        w_denom = float(np.sum(w_eff))
        if w_denom <= 0.0:
            raise ValueError("Subpopulation / domain has zero total sampling weight.")
        psi_full = np.where(d_mask[:, None], psi_mat, 0.0)
        n_active = int(np.sum(d_mask))
    else:
        w_eff = w
        w_denom = float(np.sum(w))
        psi_full = psi_mat
        n_active = n

    # Observation-level score contributions e_i so sum_i e_i = 0
    e_obs = (w_eff / w_denom)[:, None] * psi_full

    # Simple Random Sample (unclustered, unstratified) variance reference for DEFF
    srs_scale = n_active / max(n_active - 1, 1) if finite_sample_adj else 1.0
    v_srs_diag = srs_scale * np.sum(e_obs * e_obs, axis=0)

    if strata is None:
        h_codes = np.zeros(n, dtype=np.int64)
        n_strata = 1
    else:
        _, h_codes = np.unique(np.asarray(strata).astype(str), return_inverse=True)
        n_strata = int(h_codes.max()) + 1 if n > 0 else 0

    if psu is None:
        # Each observation is its own PSU
        c_codes = np.arange(n, dtype=np.int64)
    else:
        # Uniquely identify PSUs nested within strata
        psu_str = np.asarray(psu).astype(str)
        combined = np.char.add(np.char.add(h_codes.astype(str), "::"), psu_str)
        _, c_codes = np.unique(combined, return_inverse=True)

    n_total_psu = int(c_codes.max()) + 1 if n > 0 else 0

    # Aggregate score totals per PSU: e_{hc} = sum_{i in hc} e_i
    e_psu = np.zeros((n_total_psu, q), dtype=np.float64)
    np.add.at(e_psu, c_codes, e_obs)

    # Map each PSU to its stratum and FPC
    psu_stratum = np.zeros(n_total_psu, dtype=np.int64)
    psu_stratum[c_codes] = h_codes

    psu_fpc_factor = np.ones(n_total_psu, dtype=np.float64)
    if fpc is not None:
        fpc_arr = np.asarray(fpc, dtype=np.float64)
        psu_fpc_raw = np.zeros(n_total_psu, dtype=np.float64)
        psu_fpc_raw[c_codes] = fpc_arr
        for h in range(n_strata):
            mask_h = psu_stratum == h
            n_h = int(np.sum(mask_h))
            val_h = float(np.median(psu_fpc_raw[mask_h])) if n_h > 0 else 0.0
            if 0.0 < val_h <= 1.0:
                # Sampling fraction f_h supplied directly
                f_h = val_h
            elif val_h > 1.0:
                # Population PSU count N_h supplied
                f_h = min(n_h / val_h, 1.0)
            else:
                f_h = 0.0
            psu_fpc_factor[mask_h] = max(0.0, 1.0 - f_h)

    lonely_rule = lonely_psu.lower().strip()
    if lonely_rule not in {"remove", "certainty", "centered", "scaled", "error"}:
        raise ValueError(
            f"Unknown `lonely_psu={lonely_psu!r}`. "
            "Choose `'remove'`, `'certainty'`, `'centered'`, `'scaled'`, or `'error'`."
        )

    vcov = np.zeros((q, q), dtype=np.float64)
    lonely_count = 0
    non_lonely_strata = 0
    grand_psu_mean = np.mean(e_psu, axis=0) if n_total_psu > 0 else np.zeros(q)

    for h in range(n_strata):
        mask_h = psu_stratum == h
        n_h = int(np.sum(mask_h))
        if n_h == 0:
            continue
        e_h = e_psu[mask_h]
        one_minus_f = float(psu_fpc_factor[mask_h][0])

        if n_h == 1:
            lonely_count += 1
            if lonely_rule == "error":
                raise ValueError(
                    f"Stratum {h} contains only 1 PSU (`lonely_psu='error'`). "
                    "Set `lonely_psu='remove'`, `'centered'`, or `'scaled'`."
                )
            if lonely_rule in {"remove", "certainty", "scaled"}:
                continue
            if lonely_rule == "centered":
                diff = e_h - grand_psu_mean[None, :]
                vcov += one_minus_f * (diff.T @ diff)
        else:
            non_lonely_strata += 1
            mean_h = np.mean(e_h, axis=0, keepdims=True)
            diff = e_h - mean_h
            scale_h = (n_h / (n_h - 1.0)) if finite_sample_adj else 1.0
            vcov += one_minus_f * scale_h * (diff.T @ diff)

    if lonely_count > 0 and lonely_rule == "scaled" and non_lonely_strata > 0:
        vcov *= n_strata / float(non_lonely_strata)

    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    df = float(max(n_total_psu - n_strata, 1))

    with np.errstate(divide="ignore", invalid="ignore"):
        deff = np.where(v_srs_diag > 1e-20, np.diag(vcov) / v_srs_diag, 1.0)

    return VarianceSummary(
        vcov=vcov,
        se=se,
        df=df,
        deff=deff,
        n_obs=n_active,
        n_strata=n_strata,
        n_psu=n_total_psu,
        lonely_psu_count=lonely_count,
        vce_method="if",
    )


def convenient_regression_se(
    y_star: np.ndarray,
    ridit: np.ndarray,
    weights: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    psu: np.ndarray | None = None,
    fpc: np.ndarray | None = None,
    vce: str = "convenient",
    lonely_psu: str = "remove",
) -> VarianceSummary:
    """Replicate Stata `conindex` convenient regression & World Bank Ch. 8 Newey-West SEs.

    Regresses transformed health variable `y_star_i` on fractional rank `R_i` treating
    `mu_h` and `R_i` as deterministic constants (for exact 1-to-1 Stata `conindex` benchmarks).
    """
    n = y_star.shape[0]
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_norm = w / np.sum(w)

    r_mean = float(np.sum(w_norm * ridit))  # == 0.5
    r_centered = ridit - r_mean
    sigma_r2 = float(np.sum(w_norm * (r_centered**2)))
    if sigma_r2 <= 1e-18:
        raise ValueError("Ranking variable is constant (`sigma_R^2 == 0`); index SE is undefined.")

    y_mean = float(np.sum(w_norm * y_star))
    beta_1 = float(np.sum(w_norm * r_centered * (y_star - y_mean)) / sigma_r2)
    resid = (y_star - y_mean) - beta_1 * r_centered

    # Linearized OLS slope score for fixed regressor R_i: psi_i = (R_i - 0.5) * resid_i / sigma_R^2
    psi_slope = (r_centered * resid) / sigma_r2

    mode = vce.lower().strip()
    if mode == "newey":
        # Sort by fractional rank and compute lag-1 Newey-West HAC variance (O'Donnell et al. 2008 Ch. 8)
        order = np.argsort(ridit, kind="mergesort")
        e_sorted = w_norm[order] * psi_slope[order]
        df_adj = n / max(n - 2, 1)
        gamma_0 = float(np.sum(e_sorted * e_sorted))
        gamma_1 = float(np.sum(e_sorted[1:] * e_sorted[:-1])) if n > 1 else 0.0
        var_hac = max(df_adj * (gamma_0 + 2.0 * 0.5 * gamma_1), 0.0)  # Bartlett weight 1 - 1/(1+1) = 0.5 or 1?
        # Note: Stata `newey y_star R, lag(1)` uses Bartlett kernel weight w_1 = 1 - 1/(L+1) = 0.5 for lag(1)!
        vcov = np.array([[var_hac]], dtype=np.float64)
        return VarianceSummary(
            vcov=vcov,
            se=np.sqrt(np.diag(vcov)),
            df=float(max(n - 2, 1)),
            deff=None,
            n_obs=n,
            n_strata=1,
            n_psu=n,
            lonely_psu_count=0,
            vce_method="newey",
        )

    # If unclustered & unstratified, Stata `regress y_star R [pw=w], robust` uses HC1 factor n / (n - 2)
    if strata is None and psu is None:
        e_i = w_norm * psi_slope
        var_hc1 = (n / max(n - 2, 1)) * float(np.sum(e_i * e_i))
        vcov = np.array([[var_hc1]], dtype=np.float64)
        return VarianceSummary(
            vcov=vcov,
            se=np.sqrt(np.diag(vcov)),
            df=float(max(n - 2, 1)),
            deff=None,
            n_obs=n,
            n_strata=1,
            n_psu=n,
            lonely_psu_count=0,
            vce_method="convenient",
        )

    res = ultimate_cluster_variance(
        psi=psi_slope,
        weights=w,
        strata=strata,
        psu=psu,
        fpc=fpc,
        lonely_psu=lonely_psu,
    )
    return VarianceSummary(
        vcov=res.vcov,
        se=res.se,
        df=res.df,
        deff=res.deff,
        n_obs=res.n_obs,
        n_strata=res.n_strata,
        n_psu=res.n_psu,
        lonely_psu_count=res.lonely_psu_count,
        vce_method="convenient",
    )


def replicate_weights_variance(
    estimator_fn: Callable[[np.ndarray], np.ndarray | float],
    full_weights: np.ndarray,
    rep_weights: np.ndarray,
    rep_type: str = "brr",
    fay_rho: float = 0.0,
    mse: bool = True,
) -> VarianceSummary:
    """Compute variance across survey replicate weights (`BRR`, `Fay`, `JK1`, `JKn`, `Bootstrap`)."""
    theta_hat_raw = estimator_fn(full_weights)
    theta_hat = np.atleast_1d(np.asarray(theta_hat_raw, dtype=np.float64))
    q = theta_hat.shape[0]
    r_mat = np.asarray(rep_weights, dtype=np.float64)
    if r_mat.ndim != 2 or r_mat.shape[0] != full_weights.shape[0]:
        raise ValueError("`rep_weights` must have shape `(n_obs, n_replicates)`.")

    n_rep = r_mat.shape[1]
    theta_reps = np.empty((n_rep, q), dtype=np.float64)
    for r in range(n_rep):
        theta_reps[r] = np.atleast_1d(np.asarray(estimator_fn(r_mat[:, r]), dtype=np.float64))

    center = theta_hat[None, :] if mse else np.mean(theta_reps, axis=0, keepdims=True)
    diffs = theta_reps - center

    rtype = rep_type.lower().strip()
    if rtype == "brr":
        scale = 1.0 / (n_rep * ((1.0 - fay_rho) ** 2))
    elif rtype == "fay":
        rho = fay_rho if fay_rho > 0.0 else 0.5
        scale = 1.0 / (n_rep * ((1.0 - rho) ** 2))
    elif rtype in {"jk1", "jackknife"}:
        scale = (n_rep - 1.0) / float(n_rep)
    elif rtype == "jkn":
        scale = 1.0
    elif rtype in {"bootstrap", "boot"}:
        scale = 1.0 / max(n_rep - 1.0, 1.0)
    else:
        raise ValueError(
            f"Unsupported `rep_type={rep_type!r}`. Choose `'brr'`, `'fay'`, `'jk1'`, `'jkn'`, or `'bootstrap'`."
        )

    vcov = scale * (diffs.T @ diffs)
    return VarianceSummary(
        vcov=vcov,
        se=np.sqrt(np.maximum(np.diag(vcov), 0.0)),
        df=float(max(n_rep - 1, 1)),
        deff=None,
        n_obs=full_weights.shape[0],
        n_strata=1,
        n_psu=n_rep,
        lonely_psu_count=0,
        vce_method=f"replicate:{rtype}",
    )


def rao_wu_survey_bootstrap(
    estimator_fn: Callable[[np.ndarray], np.ndarray | float],
    weights: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    psu: np.ndarray | None = None,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[VarianceSummary, np.ndarray]:
    """Rao–Wu–Yue (1992) rescaled PSU complex-survey bootstrap.

    Within each stratum `h` containing `n_h >= 2` PSUs, draws `m_h = n_h - 1` PSUs with
    replacement and rescales observation weights by `w_i^* = w_i * (n_h / (n_h - 1)) * mult_{hc}`,
    guaranteeing strictly non-negative weights (`w_i^* >= 0`) and exact first- and second-order
    moment matching under stratified multistage designs.
    """
    n = len(weights) if weights is not None else 0
    if n == 0:
        raise ValueError("`weights` must be provided with non-zero length.")
    w = np.asarray(weights, dtype=np.float64)

    if strata is None:
        h_codes = np.zeros(n, dtype=np.int64)
        n_strata = 1
    else:
        _, h_codes = np.unique(np.asarray(strata).astype(str), return_inverse=True)
        n_strata = int(h_codes.max()) + 1

    if psu is None:
        c_codes = np.arange(n, dtype=np.int64)
    else:
        combined = np.char.add(np.char.add(h_codes.astype(str), "::"), np.asarray(psu).astype(str))
        _, c_codes = np.unique(combined, return_inverse=True)

    n_total_psu = int(c_codes.max()) + 1
    stratum_psus: list[np.ndarray] = []
    for h in range(n_strata):
        psus_in_h = np.unique(c_codes[h_codes == h])
        stratum_psus.append(psus_in_h)

    rng = np.random.default_rng(seed)
    theta_0 = np.atleast_1d(np.asarray(estimator_fn(w), dtype=np.float64))
    q = theta_0.shape[0]
    draws = np.empty((n_boot, q), dtype=np.float64)
    valid_draws = 0

    for _ in range(n_boot):
        psu_mult = np.ones(n_total_psu, dtype=np.float64)
        for psus_in_h in stratum_psus:
            n_h = psus_in_h.shape[0]
            if n_h <= 1:
                psu_mult[psus_in_h] = 1.0
                continue
            m_h = n_h - 1
            sampled = rng.choice(psus_in_h, size=m_h, replace=True)
            counts = np.bincount(sampled, minlength=n_total_psu)[psus_in_h]
            psu_mult[psus_in_h] = (n_h / float(m_h)) * counts

        w_boot = w * psu_mult[c_codes]
        if np.sum(w_boot) <= 0:
            continue
        try:
            val = np.atleast_1d(np.asarray(estimator_fn(w_boot), dtype=np.float64))
            if np.all(np.isfinite(val)):
                draws[valid_draws] = val
                valid_draws += 1
        except Exception:
            continue

    if valid_draws < 2:
        raise RuntimeError(
            f"Survey bootstrap produced fewer than 2 valid replicates ({valid_draws}/{n_boot})."
        )

    draws = draws[:valid_draws]
    mean_b = np.mean(draws, axis=0, keepdims=True)
    diffs = draws - mean_b
    vcov = (diffs.T @ diffs) / float(valid_draws - 1)
    summary = VarianceSummary(
        vcov=vcov,
        se=np.sqrt(np.maximum(np.diag(vcov), 0.0)),
        df=float(max(n_total_psu - n_strata, 1)),
        deff=None,
        n_obs=n,
        n_strata=n_strata,
        n_psu=n_total_psu,
        lonely_psu_count=sum(1 for p in stratum_psus if p.shape[0] == 1),
        vce_method="bootstrap",
    )
    return summary, draws


def grouped_monte_carlo_ci(
    metric_fn: Callable[[np.ndarray], float],
    estimates: np.ndarray,
    standard_errors: np.ndarray,
    bounds: tuple[float | None, float | None] = (0.0, None),
    n_sim: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Parametric truncated Monte Carlo SE & percentile CI for grouped summary metrics.

    Matches WHO `healthequal` (`sim`) and UKHSA `PHEindicatormethods` (`phe_sii`)
    by drawing subgroup rates `y_j^(m) ~ TruncatedNormal(y_j, SE_j^2, bounds)` and
    evaluating non-smooth summary statistics (e.g., `MDB`, `MDM`, `IDisp`, `Theil`, `MLD`).
    """
    est_arr = np.asarray(estimates, dtype=np.float64)
    se_arr = np.asarray(standard_errors, dtype=np.float64)
    if np.all(se_arr <= 0.0):
        pt = float(metric_fn(est_arr))
        return 0.0, pt, pt

    rng = np.random.default_rng(seed)
    low, high = bounds
    sims = np.empty(n_sim, dtype=np.float64)
    valid = 0

    noise = rng.standard_normal(size=(n_sim, est_arr.shape[0]))
    draws_mat = est_arr[None, :] + noise * se_arr[None, :]
    if low is not None:
        draws_mat = np.maximum(draws_mat, low)
    if high is not None:
        draws_mat = np.minimum(draws_mat, high)

    for m in range(n_sim):
        try:
            val = float(metric_fn(draws_mat[m]))
            if np.isfinite(val):
                sims[valid] = val
                valid += 1
        except Exception:
            continue

    if valid < 10:
        pt = float(metric_fn(est_arr))
        return float("nan"), float("nan"), float("nan")

    sims = sims[:valid]
    se_mc = float(np.std(sims, ddof=1))
    alpha = 1.0 - confidence_level
    ci_low = float(np.quantile(sims, 0.5 * alpha))
    ci_high = float(np.quantile(sims, 1.0 - 0.5 * alpha))
    return se_mc, ci_low, ci_high
