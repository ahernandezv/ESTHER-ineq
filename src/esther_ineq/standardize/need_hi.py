"""Direct & Indirect Need Standardization and Horizontal Inequity Index (`HI`).

Implements O'Donnell, van Doorslaer, Wagstaff & Lindelow (2008, Ch. 5) and Gravelle (2003):
neutralizes socioeconomic/non-need controls `Z` at survey-weighted sample means while
predicting legitimate demographic/clinical need `y_hat^X`, constructing `y_i^{IS} = y_i - y_hat_i^X + bar_y^X`,
and computing joint PSU-bootstrap standard errors for `CI`, `C_Need`, and `HI`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from esther_ineq._dataframe import to_rank_float_array
from esther_ineq.core.formula import build_design_matrix
from esther_ineq.core.glm import fit_survey_glm
from esther_ineq.core.influence import influence_concentration_index
from esther_ineq.core.results import InequalityResult, interpret_gradient_sign
from esther_ineq.core.variance import rao_wu_survey_bootstrap
from esther_ineq.measures.concentration import _canonical_ci_method, _coerce_survey_container


def standardize_health_need(
    data: Any,
    outcome: str,
    need_vars: list[str],
    non_need_vars: list[str] | None = None,
    categorical: list[str] | None = None,
    family: str = "auto",
    link: str | None = None,
    weights: str | None = None,
    strata: str | None = None,
    psu: str | None = None,
    fpc: str | None = None,
) -> pd.DataFrame:
    """Return a copy of `data` augmented with `need_expected` and `indirect_standardized` columns."""
    svy = _coerce_survey_container(data, weights=weights, strata=strata, psu=psu, fpc=fpc)
    df = svy.df.copy()
    if not need_vars:
        raise ValueError("`need_vars` must contain at least one demographic/clinical need variable.")

    all_covs = list(dict.fromkeys(list(need_vars) + list(non_need_vars or [])))
    dm = build_design_matrix(
        df,
        outcome=outcome,
        covariates=all_covs,
        categorical=categorical,
        add_intercept=True,
    )
    valid = dm.valid_mask
    y_sub = dm.y
    assert y_sub is not None
    w_sub = svy.get_weights_array(mask=valid)
    w_norm = w_sub / np.sum(w_sub)

    fam = family.lower().strip()
    if fam == "auto":
        is_bin = bool(np.all((y_sub >= 0.0) & (y_sub <= 1.0)) and set(np.unique(y_sub)).issubset({0.0, 1.0}))
        fam = "binomial" if is_bin else "gaussian"

    glm_res = fit_survey_glm(y=y_sub, X=dm.X, weights=w_sub, family=fam, link=link)

    # Neutralize non-need columns at their survey-weighted sample means (Gravelle 2003)
    X_cf = dm.X.copy()
    non_need_set = set(non_need_vars or [])
    for factor_name, col_idxs in dm.factor_groups.items():
        if factor_name in non_need_set:
            for c_idx in col_idxs:
                col_mean = float(np.sum(w_norm * dm.X[:, c_idx]))
                X_cf[:, c_idx] = col_mean

    y_hat_need = glm_res.predict_mean(X_cf)
    mean_need = float(np.sum(w_norm * y_hat_need))
    y_is = y_sub - y_hat_need + mean_need

    df["need_expected"] = np.nan
    df["indirect_standardized"] = np.nan
    df.loc[valid, "need_expected"] = y_hat_need
    df.loc[valid, "indirect_standardized"] = y_is
    return df


def horizontal_inequity(
    data: Any,
    outcome: str,
    rank: str,
    need_vars: list[str] | None = None,
    non_need_vars: list[str] | None = None,
    categorical: list[str] | None = None,
    method: str = "standard",
    bounds: tuple[float, float] | None = None,
    family: str = "auto",
    link: str | None = None,
    rank_order: str = "asc",
    favorable: bool | None = None,
    bootstrap_reps: int = 200,
    confidence_level: float = 0.95,
    seed: int = 42,
    weights: str | None = None,
    strata: str | None = None,
    psu: str | None = None,
    fpc: str | None = None,
) -> InequalityResult:
    """Estimate Unstandardized CI, Need-Expected CI, and Horizontal Inequity Index (`HI`).

    Propagates both Step-1 regression estimation error (`beta_hat`, `gamma_hat`) and
    Step-2 rank/mean uncertainty via Rao–Wu–Yue PSU-level complex-survey bootstrap.
    """
    if not need_vars:
        raise ValueError("`need_vars` (e.g., `['age', 'sex']`) is required for Horizontal Inequity.")

    svy = _coerce_survey_container(data, weights=weights, strata=strata, psu=psu, fpc=fpc)
    df = svy.df
    if rank not in df.columns:
        raise KeyError(f"`rank={rank!r}` not found in dataset.")

    all_covs = list(dict.fromkeys(list(need_vars) + list(non_need_vars or [])))
    dm = build_design_matrix(
        df,
        outcome=outcome,
        covariates=all_covs,
        categorical=categorical,
        add_intercept=True,
        extra_cols_for_na=[rank],
    )
    valid = dm.valid_mask
    y_sub = dm.y
    assert y_sub is not None
    r_sub = to_rank_float_array(df.loc[valid, rank], name=rank)
    w_full, st_full, psu_full, _ = svy.get_design_arrays()
    w_sub = w_full[valid]

    fam = family.lower().strip()
    if fam == "auto":
        is_bin = bool(np.all((y_sub >= 0.0) & (y_sub <= 1.0)) and set(np.unique(y_sub)).issubset({0.0, 1.0}))
        fam = "binomial" if is_bin else "gaussian"

    mc = _canonical_ci_method(method)
    eff_bounds = bounds
    if mc in {"wagstaff", "erreygers"} and eff_bounds is None:
        eff_bounds = (0.0, 1.0)

    non_need_set = set(non_need_vars or [])
    non_need_col_idxs: list[int] = []
    for fname, idxs in dm.factor_groups.items():
        if fname in non_need_set:
            non_need_col_idxs.extend(idxs)

    def _compute_hi_triple(w_vec: np.ndarray) -> np.ndarray:
        w_n = w_vec / np.sum(w_vec)
        glm_fit = fit_survey_glm(y=y_sub, X=dm.X, weights=w_vec, family=fam, link=link)
        X_cf = dm.X.copy()
        for c_idx in non_need_col_idxs:
            X_cf[:, c_idx] = float(np.sum(w_n * dm.X[:, c_idx]))
        y_need = glm_fit.predict_mean(X_cf)
        y_is = y_sub - y_need + float(np.sum(w_n * y_need))

        # Note: after nonlinear indirect standardization, individual y_is can slightly exceed [0, 1]
        # even while its mean stays strictly inside (0, 1); compute exact rank covariance functional
        # directly so bounded Wagstaff/Erreygers normalizations remain smooth and well-defined!
        ci_unstd, _, _ = influence_concentration_index(
            y_sub, r_sub, weights=w_vec, method=mc, bounds=eff_bounds, rank_order=rank_order
        )
        ci_need, _, _ = influence_concentration_index(
            y_need, r_sub, weights=w_vec, method=mc, bounds=eff_bounds, rank_order=rank_order
        )
        hi_val = _eval_ci_allow_standardized_overshoot(
            y_is, r_sub, w_vec, method=mc, bounds=eff_bounds, rank_order=rank_order
        )
        return np.array([ci_unstd, ci_need, hi_val], dtype=np.float64)

    pt = _compute_hi_triple(w_sub)

    if bootstrap_reps and bootstrap_reps >= 10:
        vsum, _ = rao_wu_survey_bootstrap(
            estimator_fn=_compute_hi_triple,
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
        _, psi_hi, _ = influence_concentration_index(
            y_sub, r_sub, weights=w_sub, method=mc, bounds=eff_bounds, rank_order=rank_order
        )
        se_approx = float(np.sqrt(np.sum(((w_sub / np.sum(w_sub)) * psi_hi) ** 2)))
        se_vec = np.array([se_approx, float("nan"), se_approx], dtype=np.float64)
        df_deg = float(max(len(y_sub) - 1, 1))
        n_st, n_ps = 1, len(y_sub)

    crit = float(stats.t.ppf(1.0 - 0.5 * (1.0 - confidence_level), df=df_deg))
    labels = [
        f"Unstandardized {mc} concentration index",
        f"Need-expected {mc} concentration index",
        f"Horizontal inequity index, {mc}",
    ]
    rows: list[dict[str, Any]] = []
    for k_idx, lbl in enumerate(labels):
        est_k = float(pt[k_idx])
        se_k = float(se_vec[k_idx])
        ci_l = est_k - crit * se_k
        ci_h = est_k + crit * se_k
        t_k = est_k / se_k if se_k > 0 else float("nan")
        p_k = float(2.0 * stats.t.sf(abs(t_k), df=df_deg)) if np.isfinite(t_k) else float("nan")
        rows.append(
            {
                "measure": lbl,
                "estimate": est_k,
                "se": se_k,
                "ci_low": ci_l,
                "ci_high": ci_h,
                "p_value": p_k,
                "n_obs": int(np.sum(valid)),
                "sum_weights": float(np.sum(w_sub)),
                "interpretation": interpret_gradient_sign(
                    est_k, ci_l, ci_h, null_value=0.0, rank_order=rank_order
                ),
            }
        )

    out_df = pd.DataFrame(rows)
    return InequalityResult(
        table=out_df,
        title=f"Need standardization and horizontal inequity of {outcome} by {rank}",
        metadata={
            "outcome": outcome,
            "rank": rank,
            "measures": labels,
            "need_vars": list(need_vars),
            "non_need_vars": list(non_need_vars or []),
            "favorable": favorable,
            "rank_order": rank_order,
            "data_mode": "survey",
            "vce_method": "bootstrap",
            "n_obs": int(np.sum(valid)),
            "sum_weights": float(np.sum(w_sub)),
            "n_strata": n_st,
            "n_psu": n_ps,
            "df": df_deg,
            "confidence_level": confidence_level,
            "null_value": 0.0,
        },
    )


def _eval_ci_allow_standardized_overshoot(
    y_is: np.ndarray,
    r_sub: np.ndarray,
    w_vec: np.ndarray,
    method: str,
    bounds: tuple[float, float] | None,
    rank_order: str,
) -> float:
    """Compute CI/Erreygers/Wagstaff on indirectly standardized values `y_is` without rejecting residual overshoot."""
    gc_val, _, _ = influence_concentration_index(
        y_is, r_sub, weights=w_vec, method="generalized", rank_order=rank_order
    )
    mu = float(np.average(y_is, weights=w_vec))
    if method == "generalized":
        return gc_val
    if method == "standard":
        return gc_val / mu
    a_min, b_max = (0.0, 1.0) if bounds is None else bounds
    if method == "erreygers":
        return 4.0 * gc_val / (b_max - a_min)
    if method == "wagstaff":
        return (b_max - a_min) * gc_val / ((b_max - mu) * (mu - a_min))
    return gc_val / mu
