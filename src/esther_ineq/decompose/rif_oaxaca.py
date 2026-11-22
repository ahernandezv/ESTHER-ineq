"""Bivariate Rank-Dependent RIF-I-OLS (Heckley, Gerdtham & Kjellsson 2016) & RIF-Oaxaca (Ríos-Ávila 2020).

Solves a major gap in both Python and R (CRAN):
1. `decompose_rif`: Unconditional Recentered Influence Function regression (`RIF-I-OLS`)
   for bivariate health inequality indices (`CI`, `GC`, `Erreygers`, `Wagstaff`, `Extended`,
   `Symmetric`) with complex-survey Ultimate-Cluster SEs and categorical factor grouping.
2. `decompose_oaxaca_rif`: Counterfactual Blinder–Oaxaca RIF decomposition (`oaxaca_rif`)
   of inequality differences across two groups/waves into Explained (Composition) and
   Unexplained (Structure) effects, with optional Propensity-Score IPW reweighting (`reweight=True`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from esther_ineq._dataframe import to_rank_float_array
from esther_ineq.core.formula import build_design_matrix
from esther_ineq.core.glm import fit_survey_glm
from esther_ineq.core.influence import compute_rif, influence_concentration_index
from esther_ineq.core.results import DecompositionResult
from esther_ineq.core.variance import rao_wu_survey_bootstrap, ultimate_cluster_variance
from esther_ineq.measures.concentration import _canonical_ci_method, _coerce_survey_container


def decompose_rif(
    data: Any,
    rank: str,
    formula: str | None = None,
    outcome: str | None = None,
    covariates: list[str] | None = None,
    categorical: list[str] | None = None,
    method: str = "erreygers",
    bounds: tuple[float, float] | None = None,
    v: float = 2.0,
    beta: float = 2.0,
    rank_order: str = "asc",
    favorable: bool | None = None,
    vce: str = "if",
    bootstrap_reps: int = 200,
    confidence_level: float = 0.95,
    seed: int = 42,
    weights: str | None = None,
    strata: str | None = None,
    psu: str | None = None,
    fpc: str | None = None,
    lonely_psu: str = "remove",
) -> DecompositionResult:
    """Fit bivariate RIF-I-OLS unconditional health inequality regression (Heckley et al. 2016)."""
    svy = _coerce_survey_container(
        data, weights=weights, strata=strata, psu=psu, fpc=fpc, lonely_psu=lonely_psu
    )
    df = svy.df
    if rank not in df.columns:
        raise KeyError(f"`rank={rank!r}` not found in dataset.")

    dm = build_design_matrix(
        df,
        formula=formula,
        outcome=outcome,
        covariates=covariates,
        categorical=categorical,
        add_intercept=True,
        extra_cols_for_na=[rank],
    )
    if dm.y is None or dm.outcome_name is None:
        raise ValueError("Specify outcome variable via `formula='y ~ ...'` or `outcome='y'`.")

    valid = dm.valid_mask
    y_sub = dm.y
    X_sub = dm.X
    r_sub = to_rank_float_array(df.loc[valid, rank], name=rank)
    w_full, st_full, psu_full, fpc_full = svy.get_design_arrays()
    w_sub = w_full[valid]

    mc = _canonical_ci_method(method)
    eff_bounds = bounds
    if mc in {"wagstaff", "erreygers", "extended_erreygers", "extended_wagstaff", "symmetric"} and eff_bounds is None:
        if np.all((y_sub >= 0.0) & (y_sub <= 1.0)):
            eff_bounds = (0.0, 1.0)
        else:
            raise ValueError(f"`bounds=(min, max)` required for `{mc}` when outcome exceeds [0, 1].")

    idx_est, psi_idx, _ = influence_concentration_index(
        y_sub,
        r_sub,
        weights=w_sub,
        method=mc,
        bounds=eff_bounds,
        v=v,
        beta=beta,
        rank_order=rank_order,
    )
    rif_y = compute_rif(idx_est, psi_idx)

    def _svy_vcov(param_if_sub: np.ndarray) -> np.ndarray:
        psi_full = np.zeros((len(df), param_if_sub.shape[1]), dtype=np.float64)
        psi_full[valid, :] = param_if_sub
        return ultimate_cluster_variance(
            psi=psi_full,
            weights=w_full,
            strata=st_full,
            psu=psu_full,
            fpc=fpc_full,
            domain_mask=valid,
            lonely_psu=svy.lonely_psu,
        ).vcov

    vsum_idx = ultimate_cluster_variance(
        psi=np.where(valid, np.zeros(len(df)), 0.0) + _embed_1d(psi_idx, valid, len(df)),
        weights=w_full,
        strata=st_full,
        psu=psu_full,
        fpc=fpc_full,
        domain_mask=valid,
        lonely_psu=svy.lonely_psu,
    )

    glm_rif = fit_survey_glm(
        y=rif_y, X=X_sub, weights=w_sub, family="gaussian", link="identity", vcov_fn=_svy_vcov
    )

    if vce.lower().strip() == "bootstrap" and bootstrap_reps >= 10:
        def _boot_rif_params(w_b: np.ndarray) -> np.ndarray:
            est_b, psi_b, _ = influence_concentration_index(
                y_sub, r_sub, weights=w_b, method=mc, bounds=eff_bounds, v=v, beta=beta, rank_order=rank_order
            )
            rif_b = compute_rif(est_b, psi_b)
            fit_b = fit_survey_glm(y=rif_b, X=X_sub, weights=w_b, family="gaussian", link="identity")
            return fit_b.params

        b_vsum, _ = rao_wu_survey_bootstrap(
            estimator_fn=_boot_rif_params,
            weights=w_sub,
            strata=st_full[valid] if st_full is not None else None,
            psu=psu_full[valid] if psu_full is not None else None,
            n_boot=bootstrap_reps,
            seed=seed,
        )
        cov_beta = b_vsum.vcov
        se_beta = b_vsum.se
        vce_used = "bootstrap"
    else:
        cov_beta = glm_rif.cov_params
        se_beta = glm_rif.se
        vce_used = "if"

    df_deg = vsum_idx.df
    crit = float(stats.t.ppf(1.0 - 0.5 * (1.0 - confidence_level), df=df_deg))
    w_norm = w_sub / np.sum(w_sub)
    x_bar = (X_sub * w_norm[:, None]).sum(axis=0)

    # Term-level RIF marginal effects table (plus grouped unconditional mean contributions)
    rows: list[dict[str, Any]] = []
    for k_idx, cname in enumerate(dm.col_names):
        b_k = float(glm_rif.params[k_idx])
        s_k = float(se_beta[k_idx])
        t_k = b_k / s_k if s_k > 0 else float("nan")
        p_k = float(2.0 * stats.t.sf(abs(t_k), df=df_deg)) if np.isfinite(t_k) else float("nan")
        mean_contrib = float(x_bar[k_idx] * b_k)
        rows.append(
            {
                "factor": cname,
                "rif_marginal_effect": b_k,
                "se": s_k,
                "ci_low": b_k - crit * s_k,
                "ci_high": b_k + crit * s_k,
                "p_value": p_k,
                "covariate_mean": float(x_bar[k_idx]),
                "contribution": mean_contrib,
                "pct_share": (mean_contrib / idx_est * 100.0) if abs(idx_est) > 1e-15 else float("nan"),
            }
        )

    # Factor-grouped summary in overall_summary
    ov_rows: list[dict[str, Any]] = [
        {
            "component": f"Target {mc} index",
            "estimate": idx_est,
            "se": float(vsum_idx.se[0]),
        }
    ]
    for fname, idxs in dm.factor_groups.items():
        g_vec = np.zeros(len(dm.col_names), dtype=np.float64)
        g_vec[idxs] = x_bar[idxs]
        c_f = float(g_vec @ glm_rif.params)
        se_f = float(np.sqrt(max(float(g_vec.T @ cov_beta @ g_vec), 0.0)))
        ov_rows.append(
            {
                "component": f"Factor contribution: {fname}",
                "estimate": c_f,
                "se": se_f,
            }
        )

    return DecompositionResult(
        contributions=pd.DataFrame(rows),
        overall_summary=pd.DataFrame(ov_rows),
        title=f"RIF regression decomposition of {dm.outcome_name} by {rank}",
        metadata={
            "outcome": dm.outcome_name,
            "rank": rank,
            "measures": [f"RIF regression decomposition, {mc}"],
            "favorable": favorable,
            "rank_order": rank_order,
            "data_mode": "survey",
            "vce_method": vce_used,
            "n_obs": int(np.sum(valid)),
            "sum_weights": float(np.sum(w_sub)),
            "n_strata": vsum_idx.n_strata,
            "n_psu": vsum_idx.n_psu,
            "df": df_deg,
            "confidence_level": confidence_level,
        },
    )


def decompose_oaxaca_rif(
    data: Any,
    rank: str,
    group: str,
    formula: str | None = None,
    outcome: str | None = None,
    covariates: list[str] | None = None,
    categorical: list[str] | None = None,
    group_levels: tuple[Any, Any] | None = None,
    method: str = "erreygers",
    bounds: tuple[float, float] | None = None,
    reweight: bool = False,
    rank_order: str = "asc",
    favorable: bool | None = None,
    bootstrap_reps: int = 200,
    confidence_level: float = 0.95,
    seed: int = 42,
    weights: str | None = None,
    strata: str | None = None,
    psu: str | None = None,
    fpc: str | None = None,
) -> DecompositionResult:
    """Counterfactual Blinder–Oaxaca RIF decomposition (`oaxaca_rif`, Ríos-Ávila 2020).

    Decomposes `Delta I = I(group_1) - I(group_0)` into aggregate and factor-specific
    Explained (Composition) and Unexplained (Structure) effects, with PSU-level complex
    survey bootstrap standard errors.
    """
    svy = _coerce_survey_container(data, weights=weights, strata=strata, psu=psu, fpc=fpc)
    df = svy.df
    for col in (rank, group):
        if col not in df.columns:
            raise KeyError(f"`{col}` not found in dataset.")

    dm = build_design_matrix(
        df,
        formula=formula,
        outcome=outcome,
        covariates=covariates,
        categorical=categorical,
        add_intercept=True,
        extra_cols_for_na=[rank, group],
    )
    if dm.y is None or dm.outcome_name is None:
        raise ValueError("Specify outcome variable via `formula='y ~ ...'` or `outcome='y'`.")

    valid = dm.valid_mask
    y_sub = dm.y
    X_sub = dm.X
    r_sub = to_rank_float_array(df.loc[valid, rank], name=rank)
    g_raw = df.loc[valid, group]
    w_full, st_full, psu_full, _ = svy.get_design_arrays()
    w_sub = w_full[valid]

    if group_levels is not None:
        g0_val, g1_val = group_levels
    else:
        uniq = sorted(g_raw.unique().tolist(), key=str)
        if len(uniq) != 2:
            raise ValueError(
                f"`group={group!r}` has {len(uniq)} distinct values ({uniq}); "
                "Oaxaca-RIF requires 2 groups or explicit `group_levels=(g0, g1)`."
            )
        g0_val, g1_val = uniq[0], uniq[1]

    m0 = (g_raw == g0_val).to_numpy()
    m1 = (g_raw == g1_val).to_numpy()
    if int(np.sum(m0)) < 5 or int(np.sum(m1)) < 5:
        raise ValueError(f"Insufficient observations in comparison groups ({np.sum(m0)}, {np.sum(m1)}).")

    mc = _canonical_ci_method(method)
    eff_bounds = bounds
    if mc in {"wagstaff", "erreygers"} and eff_bounds is None:
        eff_bounds = (0.0, 1.0)

    factor_names = [f for f in dm.factor_groups.keys() if f != "Intercept"]
    k_fac = len(factor_names)

    def _eval_oaxaca(w_vec: np.ndarray) -> np.ndarray:
        w0 = w_vec[m0]
        w1 = w_vec[m1]
        i0, psi0, _ = influence_concentration_index(
            y_sub[m0], r_sub[m0], weights=w0, method=mc, bounds=eff_bounds, rank_order=rank_order
        )
        i1, psi1, _ = influence_concentration_index(
            y_sub[m1], r_sub[m1], weights=w1, method=mc, bounds=eff_bounds, rank_order=rank_order
        )
        rif0 = compute_rif(i0, psi0)
        rif1 = compute_rif(i1, psi1)

        X0 = X_sub[m0]
        X1 = X_sub[m1]
        fit0 = fit_survey_glm(rif0, X0, weights=w0, family="gaussian", link="identity")
        fit1 = fit_survey_glm(rif1, X1, weights=w1, family="gaussian", link="identity")

        xbar0 = np.average(X0, axis=0, weights=w0)
        xbar1 = np.average(X1, axis=0, weights=w1)

        if reweight:
            # IPW counterfactual distribution of Group 0 reweighted to resemble Group 1 covariates
            m_both = m0 | m1
            d_ind = m1[m_both].astype(np.float64)
            ps_fit = fit_survey_glm(
                d_ind, X_sub[m_both], weights=w_vec[m_both], family="binomial", link="logit"
            )
            p_hat_0 = np.clip(ps_fit.predict_mean(X0), 1e-4, 1.0 - 1e-4)
            w0_cf = w0 * (p_hat_0 / (1.0 - p_hat_0))
            i_cf, psi_cf, _ = influence_concentration_index(
                y_sub[m0], r_sub[m0], weights=w0_cf, method=mc, bounds=eff_bounds, rank_order=rank_order
            )
            rif_cf = compute_rif(i_cf, psi_cf)
            fit_cf = fit_survey_glm(rif_cf, X0, weights=w0_cf, family="gaussian", link="identity")
            xbar_cf = np.average(X0, axis=0, weights=w0_cf)
            # Counterfactual reference coefficients beta* = fit_cf.params (Group 0 structure on reweighted X)
            b_ref = fit_cf.params
            # Aggregate explained = I_cf - I_0, unexplained = I_1 - I_cf
            tot_diff = i1 - i0
            tot_exp = float((xbar_cf - xbar0) @ fit0.params + xbar_cf @ (fit_cf.params - fit0.params))
            tot_unexp = float(tot_diff - tot_exp)
        else:
            b_ref = fit0.params
            tot_diff = i1 - i0
            tot_exp = float((xbar1 - xbar0) @ b_ref)
            tot_unexp = float(xbar1 @ (fit1.params - b_ref))

        exp_fac = np.zeros(k_fac, dtype=np.float64)
        unexp_fac = np.zeros(k_fac, dtype=np.float64)
        for j, fname in enumerate(factor_names):
            idxs = dm.factor_groups[fname]
            exp_fac[j] = float((xbar1[idxs] - xbar0[idxs]) @ b_ref[idxs])
            unexp_fac[j] = float(xbar1[idxs] @ (fit1.params[idxs] - fit0.params[idxs]))

        unexp_intercept = float(fit1.params[0] - fit0.params[0]) if dm.has_intercept else 0.0
        return np.array(
            [i0, i1, tot_diff, tot_exp, tot_unexp, *exp_fac, *unexp_fac, unexp_intercept],
            dtype=np.float64,
        )

    pt = _eval_oaxaca(w_sub)
    if bootstrap_reps and bootstrap_reps >= 10:
        vsum, _ = rao_wu_survey_bootstrap(
            estimator_fn=_eval_oaxaca,
            weights=w_sub,
            strata=st_full[valid] if st_full is not None else None,
            psu=psu_full[valid] if psu_full is not None else None,
            n_boot=bootstrap_reps,
            seed=seed,
        )
        se_vec = vsum.se
        df_deg = vsum.df
        n_st, n_ps = vsum.n_strata, vsum.n_psu
    else:
        se_vec = np.full_like(pt, np.nan)
        df_deg = float(max(int(np.sum(m0 | m1)) - 2, 1))
        n_st, n_ps = 1, int(np.sum(m0 | m1))

    crit = float(stats.t.ppf(1.0 - 0.5 * (1.0 - confidence_level), df=df_deg))
    tot_diff = float(pt[2])

    ov_rows = [
        {"component": f"Group {g0_val} {mc} index", "estimate": float(pt[0]), "se": float(se_vec[0])},
        {"component": f"Group {g1_val} {mc} index", "estimate": float(pt[1]), "se": float(se_vec[1])},
        {"component": f"Total difference: {g1_val} minus {g0_val}", "estimate": tot_diff, "se": float(se_vec[2])},
        {
            "component": "Explained composition effect",
            "estimate": float(pt[3]),
            "se": float(se_vec[3]),
        },
        {
            "component": "Unexplained structure effect",
            "estimate": float(pt[4]),
            "se": float(se_vec[4]),
        },
    ]

    fac_rows: list[dict[str, Any]] = []
    for j, fname in enumerate(factor_names):
        ex_j = float(pt[5 + j])
        se_ex_j = float(se_vec[5 + j])
        un_j = float(pt[5 + k_fac + j])
        se_un_j = float(se_vec[5 + k_fac + j])
        fac_rows.append(
            {
                "factor": fname,
                "explained": ex_j,
                "explained_se": se_ex_j,
                "unexplained": un_j,
                "unexplained_se": se_un_j,
                "contribution": ex_j + un_j,
                "pct_share": ((ex_j + un_j) / tot_diff * 100.0) if abs(tot_diff) > 1e-15 else float("nan"),
                "ci_low": ex_j - crit * se_ex_j if np.isfinite(se_ex_j) else float("nan"),
                "ci_high": ex_j + crit * se_ex_j if np.isfinite(se_ex_j) else float("nan"),
            }
        )

    unexp_int = float(pt[-1])
    se_int = float(se_vec[-1])
    fac_rows.append(
        {
            "factor": "Intercept",
            "explained": 0.0,
            "explained_se": 0.0,
            "unexplained": unexp_int,
            "unexplained_se": se_int,
            "contribution": unexp_int,
            "pct_share": (unexp_int / tot_diff * 100.0) if abs(tot_diff) > 1e-15 else float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    )

    return DecompositionResult(
        contributions=pd.DataFrame(fac_rows),
        overall_summary=pd.DataFrame(ov_rows),
        title=f"RIF-Oaxaca inequality decomposition of {dm.outcome_name} between {g1_val} and {g0_val}",
        metadata={
            "outcome": dm.outcome_name,
            "rank": rank,
            "dimension": group,
            "measures": [f"RIF-Oaxaca decomposition, {mc}"],
            "favorable": favorable,
            "rank_order": rank_order,
            "data_mode": "survey",
            "vce_method": "bootstrap",
            "n_obs": int(np.sum(m0 | m1)),
            "sum_weights": float(np.sum(w_sub[m0 | m1])),
            "n_strata": n_st,
            "n_psu": n_ps,
            "df": df_deg,
            "confidence_level": confidence_level,
        },
    )


def _embed_1d(sub_arr: np.ndarray, mask: np.ndarray, total_len: int) -> np.ndarray:
    out = np.zeros(total_len, dtype=np.float64)
    out[mask] = sub_arr
    return out
