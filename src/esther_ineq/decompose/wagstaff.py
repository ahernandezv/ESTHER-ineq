"""Wagstaff, van Doorslaer & Watanabe (2003) Regression-Based Decomposition of Health Inequality.

Supports:
- R/Stata-style formulas (`"stunting ~ C(mother_edu) + C(area) + sanitation + age"`) and column lists
- Automatic reference-invariant summation across dummy columns of categorical factors `C(...)`
- Linear WLS/OLS (`link="identity"`) and Nonlinear GLM (`logit`, `probit`, `log`) via
  Average Marginal Effects (`AME`, van Doorslaer, Koolman & Jones 2004) or `MEM`
- Standard (`CI`), Generalized (`GC`), Erreygers (`E`), and Wagstaff (`W`) indices
- Rao–Wu–Yue PSU complex-survey bootstrap SEs and 95% CIs on factor contributions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from esther_ineq._dataframe import to_rank_float_array
from esther_ineq.core.formula import build_design_matrix
from esther_ineq.core.glm import fit_survey_glm
from esther_ineq.core.influence import (
    influence_concentration_index,
    influence_rank_functional_raw,
)
from esther_ineq.core.ranks import compute_fractional_ranks
from esther_ineq.core.results import DecompositionResult
from esther_ineq.core.variance import rao_wu_survey_bootstrap
from esther_ineq.measures.concentration import _canonical_ci_method, _coerce_survey_container


def decompose_wagstaff(
    data: Any,
    rank: str,
    formula: str | None = None,
    outcome: str | None = None,
    covariates: list[str] | None = None,
    categorical: list[str] | None = None,
    method: str = "standard",
    bounds: tuple[float, float] | None = None,
    family: str = "gaussian",
    link: str | None = None,
    marginal_effects: str = "ame",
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
    """Decompose a Concentration Index into deterministic factor contributions + residual."""
    svy = _coerce_survey_container(data, weights=weights, strata=strata, psu=psu, fpc=fpc)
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
        raise ValueError(
            "Outcome variable missing: specify LHS in `formula='y ~ x1 + x2'` or pass `outcome='y'`."
        )

    valid = dm.valid_mask
    y_sub = dm.y
    X_sub = dm.X
    r_sub = to_rank_float_array(df.loc[valid, rank], name=rank)
    w_full, st_full, psu_full, _ = svy.get_design_arrays()
    w_sub = w_full[valid]

    mc = _canonical_ci_method(method)
    if mc not in {"standard", "generalized", "erreygers", "wagstaff"}:
        raise ValueError(
            f"Wagstaff decomposition supports `'standard'`, `'generalized'`, `'erreygers'`, or `'wagstaff'`, got `{method}`."
        )

    eff_bounds = bounds
    if mc in {"erreygers", "wagstaff"} and eff_bounds is None:
        if np.all((y_sub >= 0.0) & (y_sub <= 1.0)):
            eff_bounds = (0.0, 1.0)
        else:
            raise ValueError(f"`bounds=(min, max)` required for `{mc}` when outcome exceeds [0, 1].")

    factor_names = [f for f in dm.factor_groups.keys() if f != "Intercept"]
    if not factor_names:
        raise ValueError("Model contains no explanatory factors beyond the intercept.")
    n_factors = len(factor_names)
    me_mode = marginal_effects.lower().strip()

    def _compute_decomp_vector(w_vec: np.ndarray) -> tuple[np.ndarray, list[float], list[float]]:
        w_n = w_vec / np.sum(w_vec)
        mu_y = float(np.sum(w_n * y_sub))

        total_idx, _, ranks = influence_concentration_index(
            y_sub, r_sub, weights=w_vec, method=mc, bounds=eff_bounds, rank_order=rank_order
        )
        glm_fit = fit_survey_glm(y=y_sub, X=X_sub, weights=w_vec, family=family, link=link)

        if glm_fit.link == "identity":
            slopes = glm_fit.params.copy()
        elif me_mode == "ame":
            avg_dmu = float(np.sum(w_n * glm_fit.dmu_deta))
            slopes = glm_fit.params * avg_dmu
        elif me_mode == "mem":
            x_bar = (X_sub * w_n[:, None]).sum(axis=0, keepdims=True)
            dmu_at_mean = float(glm_fit.predict_dmu_deta(x_bar)[0])
            slopes = glm_fit.params * dmu_at_mean
        else:
            raise ValueError("`marginal_effects` must be `'ame'` or `'mem'`.")

        # Scaling factor omega(mu_y) such that I = omega(mu_y) * GC(y)
        a_min, b_max = (0.0, 1.0) if eff_bounds is None else eff_bounds
        if mc == "standard":
            omega = 1.0 / mu_y
        elif mc == "generalized":
            omega = 1.0
        elif mc == "erreygers":
            omega = 4.0 / (b_max - a_min)
        else:  # wagstaff
            omega = (b_max - a_min) / ((b_max - mu_y) * (mu_y - a_min))

        fac_contribs = np.zeros(n_factors, dtype=np.float64)
        fac_elast: list[float] = []
        fac_ci: list[float] = []

        for f_idx, fname in enumerate(factor_names):
            col_idxs = dm.factor_groups[fname]
            c_sum = 0.0
            el_sum = 0.0
            bx_sum = 0.0
            bgc_sum = 0.0
            for k in col_idxs:
                xk = X_sub[:, k]
                xk_bar = float(np.sum(w_n * xk))
                gc_k, _ = influence_rank_functional_raw(xk, w_vec, ranks, scheme="standard")
                b_k = float(slopes[k])
                c_sum += omega * b_k * gc_k
                el_sum += (b_k * xk_bar) / mu_y if abs(mu_y) > 1e-15 else 0.0
                bx_sum += b_k * xk_bar
                bgc_sum += b_k * gc_k

            fac_contribs[f_idx] = c_sum
            fac_elast.append(el_sum)
            if len(col_idxs) == 1:
                xk = X_sub[:, col_idxs[0]]
                xk_bar = float(np.sum(w_n * xk))
                gc_k, _ = influence_rank_functional_raw(xk, w_vec, ranks, scheme="standard")
                fac_ci.append(gc_k / xk_bar if abs(xk_bar) > 1e-15 else float("nan"))
            else:
                fac_ci.append(bgc_sum / bx_sum if abs(bx_sum) > 1e-15 else float("nan"))

        explained = float(np.sum(fac_contribs))
        residual = float(total_idx - explained)
        # Return vector: [total_idx, explained, residual, *fac_contribs]
        vec = np.array([total_idx, explained, residual, *fac_contribs], dtype=np.float64)
        return vec, fac_elast, fac_ci

    pt_vec, elasticities, factor_cis = _compute_decomp_vector(w_sub)
    total_est = float(pt_vec[0])
    explained_est = float(pt_vec[1])
    resid_est = float(pt_vec[2])
    contrib_ests = pt_vec[3:]

    if bootstrap_reps and bootstrap_reps >= 10:
        vsum, _ = rao_wu_survey_bootstrap(
            estimator_fn=lambda w_b: _compute_decomp_vector(w_b)[0],
            weights=w_sub,
            strata=st_full[valid] if st_full is not None else None,
            psu=psu_full[valid] if psu_full is not None else None,
            n_boot=bootstrap_reps,
            seed=seed,
        )
        se_vec = vsum.se
        df_deg = vsum.df
        n_st, n_ps = vsum.n_strata, vsum.n_psu
        vce_used = "bootstrap"
    else:
        se_vec = np.full_like(pt_vec, np.nan)
        df_deg = float(max(len(y_sub) - X_sub.shape[1], 1))
        n_st, n_ps = 1, len(y_sub)
        vce_used = "none"

    crit = float(stats.t.ppf(1.0 - 0.5 * (1.0 - confidence_level), df=df_deg))
    rows: list[dict[str, Any]] = []

    for j, fname in enumerate(factor_names):
        c_val = float(contrib_ests[j])
        se_j = float(se_vec[3 + j])
        pct = (c_val / total_est * 100.0) if abs(total_est) > 1e-15 else float("nan")
        t_j = c_val / se_j if (np.isfinite(se_j) and se_j > 0) else float("nan")
        p_j = float(2.0 * stats.t.sf(abs(t_j), df=df_deg)) if np.isfinite(t_j) else float("nan")
        rows.append(
            {
                "factor": fname,
                "elasticity": elasticities[j],
                "factor_ci": factor_cis[j],
                "contribution": c_val,
                "pct_share": pct,
                "se": se_j,
                "ci_low": c_val - crit * se_j if np.isfinite(se_j) else float("nan"),
                "ci_high": c_val + crit * se_j if np.isfinite(se_j) else float("nan"),
                "p_value": p_j,
            }
        )

    # Append Residual row so percentages sum to 100.00%
    se_res = float(se_vec[2])
    pct_res = (resid_est / total_est * 100.0) if abs(total_est) > 1e-15 else float("nan")
    rows.append(
        {
            "factor": "Residual",
            "elasticity": float("nan"),
            "factor_ci": float("nan"),
            "contribution": resid_est,
            "pct_share": pct_res,
            "se": se_res,
            "ci_low": resid_est - crit * se_res if np.isfinite(se_res) else float("nan"),
            "ci_high": resid_est + crit * se_res if np.isfinite(se_res) else float("nan"),
            "p_value": float("nan"),
        }
    )

    mc_disp = mc.capitalize() if mc in {"erreygers", "wagstaff"} else mc
    overall_df = pd.DataFrame(
        [
            {
                "component": f"Total {mc_disp} concentration index",
                "estimate": total_est,
                "pct_share": 100.0,
                "se": float(se_vec[0]),
            },
            {
                "component": "Explained by model variables",
                "estimate": explained_est,
                "pct_share": (explained_est / total_est * 100.0) if abs(total_est) > 1e-15 else float("nan"),
                "se": float(se_vec[1]),
            },
            {
                "component": "Unexplained residual",
                "estimate": resid_est,
                "pct_share": pct_res,
                "se": se_res,
            },
        ]
    )

    return DecompositionResult(
        contributions=pd.DataFrame(rows),
        overall_summary=overall_df,
        title=f"Wagstaff inequality decomposition of {dm.outcome_name} by {rank}",
        metadata={
            "outcome": dm.outcome_name,
            "rank": rank,
            "measures": [f"Wagstaff decomposition, {mc}"],
            "favorable": favorable,
            "rank_order": rank_order,
            "data_mode": "survey",
            "vce_method": vce_used,
            "n_obs": int(np.sum(valid)),
            "sum_weights": float(np.sum(w_sub)),
            "n_strata": n_st,
            "n_psu": n_ps,
            "df": df_deg,
            "confidence_level": confidence_level,
        },
    )
