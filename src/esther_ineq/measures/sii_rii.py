"""Slope Index of Inequality (SII) & Relative Index of Inequality (RII) Engine.

Implements:
1. `method="logit_marginal"` (default for binary/proportion outcomes): Survey-weighted
   Logistic GLM on Ridit score (+ optional covariates via G-computation) with analytical
   Delta-method SEs and log-scale RII confidence intervals (matching WHO `healthequal`
   and Pelotas `ICEHmeasures::siilogit`).
2. `method="moreno_betancur"` (Moreno-Betancur et al., 2015, *Epidemiology*): Survey-weighted
   Identity-link GLM for additive SII (`beta_SII`) and Modified Poisson Log-link GLM
   with complex-survey sandwich SEs for multiplicative RII (`exp(beta_RII)`).
3. `method="linear"`: Survey-weighted Gaussian WLS on microdata; inverse-variance WLS
   + optional logit/log transformation & Monte Carlo CIs on `GroupedHealthData`
   (matching UKHSA `PHEindicatormethods::phe_sii` & WHO `healthequal`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import special, stats

from esther_ineq._dataframe import to_clean_float_array, to_rank_float_array
from esther_ineq.core.containers import GroupedHealthData
from esther_ineq.core.formula import build_design_matrix
from esther_ineq.core.glm import fit_survey_glm
from esther_ineq.core.ranks import compute_fractional_ranks
from esther_ineq.core.results import InequalityResult, interpret_gradient_sign
from esther_ineq.core.variance import ultimate_cluster_variance
from esther_ineq.measures.concentration import _coerce_survey_container


def sii_rii(
    data: Any,
    outcome: str | None = None,
    rank: str | None = None,
    method: str = "auto",
    covariates: list[str] | None = None,
    categorical: list[str] | None = None,
    rank_order: str = "asc",
    strata_for_ridit: str | None = None,
    favorable: bool | None = None,
    scale: float = 1.0,
    confidence_level: float = 0.95,
    n_sim: int = 2000,
    seed: int = 42,
    weights: str | None = None,
    strata: str | None = None,
    psu: str | None = None,
    fpc: str | None = None,
    lonely_psu: str = "remove",
) -> InequalityResult:
    """Estimate the Slope Index of Inequality (SII) and Relative Index of Inequality (RII)."""
    if isinstance(data, GroupedHealthData):
        return _grouped_sii_rii(
            data,
            method=method,
            rank_order=rank_order,
            confidence_level=confidence_level,
            n_sim=n_sim,
            seed=seed,
        )

    if outcome is None or rank is None:
        raise ValueError("`outcome` and `rank` column names are required for microdata SII/RII.")

    svy = _coerce_survey_container(
        data, weights=weights, strata=strata, psu=psu, fpc=fpc, lonely_psu=lonely_psu
    )
    df = svy.df
    for col in (outcome, rank):
        if col not in df.columns:
            raise KeyError(f"`{col}` not found in dataset.")

    req = [outcome, rank] + list(covariates or []) + ([strata_for_ridit] if strata_for_ridit else [])
    valid = df[req].notna().all(axis=1).to_numpy()
    if not np.any(valid):
        raise ValueError("No complete observations available for SII/RII estimation.")

    df_sub = df.loc[valid].reset_index(drop=True)
    y_sub = pd.to_numeric(df_sub[outcome], errors="coerce").to_numpy(dtype=np.float64)
    r_raw = to_rank_float_array(df_sub[rank], name=rank)
    w_full, st_full, psu_full, fpc_full = svy.get_design_arrays()
    w_sub = w_full[valid]
    w_norm = w_sub / np.sum(w_sub)

    ridit_strata = df_sub[strata_for_ridit].to_numpy() if strata_for_ridit else None
    ranks = compute_fractional_ranks(
        r_raw, weights=w_sub, rank_order=rank_order, strata_for_ridit=ridit_strata
    )
    ridit_vec = ranks.ridit

    is_binary_prop = bool(np.all((y_sub >= 0.0) & (y_sub <= 1.0)) and np.any(y_sub > 0.0) and np.any(y_sub < 1.0))
    m_norm = method.lower().strip()
    if m_norm == "auto":
        m_norm = "logit_marginal" if is_binary_prop else "linear"

    # Build design matrix X = [1, ridit, Z...]
    df_model = df_sub.copy()
    df_model["__ridit__"] = ridit_vec
    cov_terms = ["__ridit__"] + list(covariates or [])
    dm = build_design_matrix(
        df_model,
        outcome=outcome,
        covariates=cov_terms,
        categorical=categorical,
        add_intercept=True,
    )
    X_mat = dm.X
    ridit_col_idx = dm.col_names.index("__ridit__")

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

    # Obtain design degrees of freedom & DEFF on outcome
    vsum_meta = ultimate_cluster_variance(
        psi=np.where(valid, pd.to_numeric(df[outcome], errors="coerce").fillna(0.0).to_numpy() - float(np.sum(w_norm * y_sub)), 0.0),
        weights=w_full,
        strata=st_full,
        psu=psu_full,
        fpc=fpc_full,
        domain_mask=valid,
        lonely_psu=svy.lonely_psu,
    )
    df_deg = vsum_meta.df
    alpha_tail = 1.0 - confidence_level
    crit = float(stats.t.ppf(1.0 - 0.5 * alpha_tail, df=df_deg))

    if m_norm in {"logit_marginal", "probit_marginal"}:
        if not np.all((y_sub >= 0.0) & (y_sub <= 1.0)):
            raise ValueError(
                f"`method={m_norm!r}` requires `outcome` in [0, 1]. "
                "Rescale proportions to [0, 1] (and pass `scale=100` if desired) or use `method='linear'` / `'moreno_betancur'`."
            )
        lnk = "logit" if m_norm == "logit_marginal" else "probit"
        glm_res = fit_survey_glm(
            y=y_sub, X=X_mat, weights=w_sub, family="binomial", link=lnk, vcov_fn=_svy_vcov
        )
        X1 = X_mat.copy()
        X0 = X_mat.copy()
        X1[:, ridit_col_idx] = 1.0
        X0[:, ridit_col_idx] = 0.0

        p1 = glm_res.predict_mean(X1)
        p0 = glm_res.predict_mean(X0)
        d1 = glm_res.predict_dmu_deta(X1)
        d0 = glm_res.predict_dmu_deta(X0)

        mu1 = float(np.sum(w_norm * p1))
        mu0 = float(np.sum(w_norm * p0))
        grad_mu1 = (X1 * (w_norm * d1)[:, None]).sum(axis=0)
        grad_mu0 = (X0 * (w_norm * d0)[:, None]).sum(axis=0)

        sii_est = (mu1 - mu0) * scale
        grad_sii = (grad_mu1 - grad_mu0) * scale
        sii_se = float(np.sqrt(max(float(grad_sii.T @ glm_res.cov_params @ grad_sii), 0.0)))
        sii_ci = (sii_est - crit * sii_se, sii_est + crit * sii_se)
        sii_t = sii_est / sii_se if sii_se > 0 else float("nan")
        sii_p = float(2.0 * stats.t.sf(abs(sii_t), df=df_deg)) if np.isfinite(sii_t) else float("nan")

        rii_est = mu1 / max(mu0, 1e-15)
        grad_log_rii = grad_mu1 / max(mu1, 1e-15) - grad_mu0 / max(mu0, 1e-15)
        se_log_rii = float(np.sqrt(max(float(grad_log_rii.T @ glm_res.cov_params @ grad_log_rii), 0.0)))
        rii_se = rii_est * se_log_rii
        log_rii = float(np.log(max(rii_est, 1e-15)))
        rii_ci = (float(np.exp(log_rii - crit * se_log_rii)), float(np.exp(log_rii + crit * se_log_rii)))
        rii_t = log_rii / se_log_rii if se_log_rii > 0 else float("nan")
        rii_p = float(2.0 * stats.t.sf(abs(rii_t), df=df_deg)) if np.isfinite(rii_t) else float("nan")

    elif m_norm == "moreno_betancur":
        # 1. Additive SII via Identity-link GLM (Binomial identity if [0,1] converges, else Gaussian WLS with survey sandwich SEs)
        fam_sii = "binomial" if is_binary_prop else "gaussian"
        glm_sii = fit_survey_glm(
            y=y_sub, X=X_mat, weights=w_sub, family=fam_sii, link="identity", vcov_fn=_svy_vcov
        )
        if is_binary_prop and not glm_sii.converged:
            # Standard semiparametric least-false additive estimator: Gaussian identity + survey sandwich SEs
            glm_sii = fit_survey_glm(
                y=y_sub, X=X_mat, weights=w_sub, family="gaussian", link="identity", vcov_fn=_svy_vcov
            )
        sii_est = float(glm_sii.params[ridit_col_idx]) * scale
        sii_se = float(glm_sii.se[ridit_col_idx]) * scale
        sii_ci = (sii_est - crit * sii_se, sii_est + crit * sii_se)
        sii_t = sii_est / sii_se if sii_se > 0 else float("nan")
        sii_p = float(2.0 * stats.t.sf(abs(sii_t), df=df_deg)) if np.isfinite(sii_t) else float("nan")

        # 2. Multiplicative RII via Modified Poisson Log-link GLM with survey sandwich SEs (Zou 2004 / Moreno-Betancur 2015)
        if np.any(y_sub < 0.0):
            raise ValueError("`method='moreno_betancur'` RII requires non-negative outcome values (`y >= 0`).")
        glm_rii = fit_survey_glm(
            y=y_sub, X=X_mat, weights=w_sub, family="poisson", link="log", vcov_fn=_svy_vcov
        )
        log_rii = float(glm_rii.params[ridit_col_idx])
        se_log_rii = float(glm_rii.se[ridit_col_idx])
        rii_est = float(np.exp(log_rii))
        rii_se = rii_est * se_log_rii
        rii_ci = (float(np.exp(log_rii - crit * se_log_rii)), float(np.exp(log_rii + crit * se_log_rii)))
        rii_t = log_rii / se_log_rii if se_log_rii > 0 else float("nan")
        rii_p = float(2.0 * stats.t.sf(abs(rii_t), df=df_deg)) if np.isfinite(rii_t) else float("nan")

    elif m_norm in {"linear", "ols", "wls"}:
        glm_lin = fit_survey_glm(
            y=y_sub, X=X_mat, weights=w_sub, family="gaussian", link="identity", vcov_fn=_svy_vcov
        )
        X1 = X_mat.copy()
        X0 = X_mat.copy()
        X1[:, ridit_col_idx] = 1.0
        X0[:, ridit_col_idx] = 0.0
        mu1 = float(np.sum(w_norm * (X1 @ glm_lin.params)))
        mu0 = float(np.sum(w_norm * (X0 @ glm_lin.params)))
        grad_mu1 = (X1 * w_norm[:, None]).sum(axis=0)
        grad_mu0 = (X0 * w_norm[:, None]).sum(axis=0)

        sii_est = float(glm_lin.params[ridit_col_idx]) * scale
        sii_se = float(glm_lin.se[ridit_col_idx]) * scale
        sii_ci = (sii_est - crit * sii_se, sii_est + crit * sii_se)
        sii_t = sii_est / sii_se if sii_se > 0 else float("nan")
        sii_p = float(2.0 * stats.t.sf(abs(sii_t), df=df_deg)) if np.isfinite(sii_t) else float("nan")

        if mu0 > 1e-12 and mu1 > 1e-12:
            rii_est = mu1 / mu0
            grad_log_rii = grad_mu1 / mu1 - grad_mu0 / mu0
            se_log_rii = float(np.sqrt(max(float(grad_log_rii.T @ glm_lin.cov_params @ grad_log_rii), 0.0)))
            rii_se = rii_est * se_log_rii
            log_rii = float(np.log(rii_est))
            rii_ci = (float(np.exp(log_rii - crit * se_log_rii)), float(np.exp(log_rii + crit * se_log_rii)))
            rii_t = log_rii / se_log_rii if se_log_rii > 0 else float("nan")
            rii_p = float(2.0 * stats.t.sf(abs(rii_t), df=df_deg)) if np.isfinite(rii_t) else float("nan")
        else:
            rii_est = mu1 / mu0 if abs(mu0) > 1e-12 else float("nan")
            rii_se = float("nan")
            rii_ci = (float("nan"), float("nan"))
            rii_p = float("nan")
    else:
        raise ValueError(
            f"Unknown `method={method!r}`. Choose `'auto'`, `'logit_marginal'`, `'probit_marginal'`, `'moreno_betancur'`, or `'linear'`."
        )

    deff_val = float(vsum_meta.deff[0]) if vsum_meta.deff is not None else float("nan")
    rows = [
        {
            "measure": "Slope index of inequality",
            "estimate": sii_est,
            "se": sii_se,
            "ci_low": sii_ci[0],
            "ci_high": sii_ci[1],
            "p_value": sii_p,
            "n_obs": int(np.sum(valid)),
            "sum_weights": float(np.sum(w_sub)),
            "deff": deff_val,
            "interpretation": interpret_gradient_sign(
                sii_est, sii_ci[0], sii_ci[1], null_value=0.0, rank_order=rank_order
            ),
        },
        {
            "measure": "Relative index of inequality",
            "estimate": rii_est,
            "se": rii_se,
            "ci_low": rii_ci[0],
            "ci_high": rii_ci[1],
            "p_value": rii_p,
            "n_obs": int(np.sum(valid)),
            "sum_weights": float(np.sum(w_sub)),
            "deff": deff_val,
            "interpretation": interpret_gradient_sign(
                rii_est, rii_ci[0], rii_ci[1], null_value=1.0, rank_order=rank_order
            ),
        },
    ]
    out_df = pd.DataFrame(rows)
    return InequalityResult(
        table=out_df,
        title=f"Slope and relative indices of inequality of {outcome} by {rank}",
        metadata={
            "outcome": outcome,
            "rank": rank,
            "measures": ["Slope index of inequality", "Relative index of inequality"],
            "sii_rii_method": m_norm,
            "favorable": favorable,
            "rank_order": rank_order,
            "data_mode": "survey",
            "vce_method": "if",
            "n_obs": int(np.sum(valid)),
            "sum_weights": float(np.sum(w_sub)),
            "n_strata": vsum_meta.n_strata,
            "n_psu": vsum_meta.n_psu,
            "df": df_deg,
            "mean_deff": deff_val,
            "confidence_level": confidence_level,
            "null_value": 0.0,
            "null_value_map": {
                "Slope index of inequality": 0.0,
                "Relative index of inequality": 1.0,
            },
        },
    )


def _grouped_sii_rii(
    gdata: GroupedHealthData,
    method: str = "auto",
    rank_order: str = "asc",
    confidence_level: float = 0.95,
    n_sim: int = 2000,
    seed: int = 42,
) -> InequalityResult:
    """Estimate SII and RII from disaggregated subgroup tables (WHO `healthequal` / UKHSA `phe_sii`)."""
    if not gdata.ordered:
        raise ValueError("SII and RII require an ordered dimension (`ordered=True`).")

    df = gdata.df
    y_j = to_clean_float_array(df[gdata.estimate], name=gdata.estimate)
    pop_j = (
        to_clean_float_array(df[gdata.population], name=gdata.population)
        if gdata.population is not None
        else np.ones(len(df), dtype=np.float64)
    )
    se_j = (
        to_clean_float_array(df[gdata.se], name=gdata.se)
        if gdata.se is not None
        else np.zeros(len(df), dtype=np.float64)
    )
    scale = gdata.scale
    p_j = pop_j / np.sum(pop_j)
    r_j = compute_fractional_ranks(
        np.arange(len(df), dtype=np.float64), weights=p_j, rank_order=rank_order
    ).ridit

    m_norm = method.lower().strip()
    y_prop = y_j / scale
    is_prop = bool(np.all((y_prop > 0.0) & (y_prop < 1.0)))
    if m_norm == "auto":
        m_norm = "logit_marginal" if is_prop else "linear"

    def _fit_once(vals: np.ndarray) -> tuple[float, float]:
        X_g = np.column_stack([np.ones(len(vals)), r_j])
        if m_norm == "logit_marginal":
            prop_v = np.clip(vals / scale, 1e-6, 1.0 - 1e-6)
            logit_v = special.logit(prop_v)
            # Delta-transformed inverse-variance weights if SEs positive, else population shares
            if np.all(se_j > 0.0):
                se_prop = se_j / scale
                w_fit = (prop_v * (1.0 - prop_v) / np.maximum(se_prop, 1e-8)) ** 2
            else:
                w_fit = p_j * prop_v * (1.0 - prop_v)
            glm_g = fit_survey_glm(logit_v, X_g, weights=w_fit, family="gaussian", link="identity")
            p1 = float(special.expit(glm_g.params[0] + glm_g.params[1]))
            p0 = float(special.expit(glm_g.params[0]))
            return (p1 - p0) * scale, p1 / max(p0, 1e-15)
        if m_norm in {"log", "moreno_betancur"}:
            pos_v = np.maximum(vals, 1e-8)
            log_v = np.log(pos_v)
            w_fit = (pos_v / np.maximum(se_j, 1e-8)) ** 2 if np.all(se_j > 0.0) else p_j
            glm_g = fit_survey_glm(log_v, X_g, weights=w_fit, family="gaussian", link="identity")
            y1 = float(np.exp(glm_g.params[0] + glm_g.params[1]))
            y0 = float(np.exp(glm_g.params[0]))
            return y1 - y0, y1 / max(y0, 1e-15)
        # Linear WLS
        w_fit = (1.0 / np.maximum(se_j, 1e-8) ** 2) if np.all(se_j > 0.0) else p_j
        glm_g = fit_survey_glm(vals, X_g, weights=w_fit, family="gaussian", link="identity")
        y1 = float(glm_g.params[0] + glm_g.params[1])
        y0 = float(glm_g.params[0])
        return y1 - y0, y1 / y0 if abs(y0) > 1e-12 else float("nan")

    sii_pt, rii_pt = _fit_once(y_j)

    if np.any(se_j > 0.0) and n_sim >= 50:
        rng = np.random.default_rng(seed)
        draws = y_j[None, :] + rng.standard_normal((n_sim, len(y_j))) * se_j[None, :]
        if is_prop:
            draws = np.clip(draws, 1e-5 * scale, (1.0 - 1e-5) * scale)
        else:
            draws = np.maximum(draws, 1e-6)

        sii_sims = np.empty(n_sim, dtype=np.float64)
        rii_sims = np.empty(n_sim, dtype=np.float64)
        for i in range(n_sim):
            s_i, r_i = _fit_once(draws[i])
            sii_sims[i] = s_i
            rii_sims[i] = r_i

        alpha_t = 1.0 - confidence_level
        sii_se = float(np.nanstd(sii_sims, ddof=1))
        sii_ci = (
            float(np.nanquantile(sii_sims, 0.5 * alpha_t)),
            float(np.nanquantile(sii_sims, 1.0 - 0.5 * alpha_t)),
        )
        log_rii_sims = np.log(np.maximum(rii_sims, 1e-15))
        se_log_rii = float(np.nanstd(log_rii_sims, ddof=1))
        rii_se = rii_pt * se_log_rii
        rii_ci = (
            float(np.nanquantile(rii_sims, 0.5 * alpha_t)),
            float(np.nanquantile(rii_sims, 1.0 - 0.5 * alpha_t)),
        )
        sii_p = float(2.0 * stats.norm.sf(abs(sii_pt / sii_se))) if sii_se > 0 else float("nan")
        rii_p = float(2.0 * stats.norm.sf(abs(np.log(max(rii_pt, 1e-15)) / se_log_rii))) if se_log_rii > 0 else float("nan")
    else:
        sii_se = rii_se = float("nan")
        sii_ci = rii_ci = (float("nan"), float("nan"))
        sii_p = rii_p = float("nan")

    rows = [
        {
            "measure": "Slope index of inequality",
            "estimate": sii_pt,
            "se": sii_se,
            "ci_low": sii_ci[0],
            "ci_high": sii_ci[1],
            "p_value": sii_p,
            "n_obs": len(df),
            "sum_weights": float(np.sum(pop_j)),
            "interpretation": interpret_gradient_sign(
                sii_pt, sii_ci[0], sii_ci[1], null_value=0.0, rank_order=rank_order
            ),
        },
        {
            "measure": "Relative index of inequality",
            "estimate": rii_pt,
            "se": rii_se,
            "ci_low": rii_ci[0],
            "ci_high": rii_ci[1],
            "p_value": rii_p,
            "n_obs": len(df),
            "sum_weights": float(np.sum(pop_j)),
            "interpretation": interpret_gradient_sign(
                rii_pt, rii_ci[0], rii_ci[1], null_value=1.0, rank_order=rank_order
            ),
        },
    ]
    return InequalityResult(
        table=pd.DataFrame(rows),
        title=f"Slope and relative indices of inequality by {gdata.subgroup}",
        metadata={
            "outcome": gdata.estimate,
            "dimension": gdata.subgroup,
            "measures": ["Slope index of inequality", "Relative index of inequality"],
            "favorable": gdata.favorable,
            "rank_order": rank_order,
            "data_mode": "grouped",
            "vce_method": "delta_mc",
            "confidence_level": confidence_level,
            "null_value": 0.0,
            "null_value_map": {
                "Slope index of inequality": 0.0,
                "Relative index of inequality": 1.0,
            },
        },
    )
