"""Rank-dependent Concentration Indices, Subgroup Comparisons, and Concentration/Lorenz Curves."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg, stats

from esther_ineq._dataframe import to_clean_float_array, to_rank_float_array
from esther_ineq.core.containers import GroupedHealthData, SurveyHealthData
from esther_ineq.core.influence import (
    influence_concentration_index,
    influence_curve_ordinates,
)
from esther_ineq.core.ranks import compute_fractional_ranks, evaluate_tie_integrated_weights
from esther_ineq.core.results import CurveResult, InequalityResult, interpret_gradient_sign
from esther_ineq.core.variance import (
    VarianceSummary,
    convenient_regression_se,
    rao_wu_survey_bootstrap,
    replicate_weights_variance,
    ultimate_cluster_variance,
)

METHOD_LABELS: dict[str, str] = {
    "standard": "Standard concentration index",
    "generalized": "Generalized concentration index",
    "modified": "Modified concentration index",
    "wagstaff": "Wagstaff concentration index",
    "erreygers": "Erreygers concentration index",
    "extended": "Extended concentration index",
    "extended_generalized": "Extended generalized concentration index",
    "extended_erreygers": "Extended Erreygers concentration index",
    "extended_wagstaff": "Extended Wagstaff concentration index",
    "symmetric": "Symmetric bounded concentration index",
    "symmetric_relative": "Symmetric relative concentration index",
    "symmetric_generalized": "Symmetric generalized concentration index",
}


def _canonical_ci_method(method: str) -> str:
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
    m = method.lower().strip()
    return aliases.get(m, m)


def _transformed_y_for_convenient_reg(
    h: np.ndarray,
    weights: np.ndarray,
    method: str,
    bounds: tuple[float, float] | None,
    v: float,
    beta: float,
    rank_values: np.ndarray,
    rank_order: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `y_star` and effective regressor so OLS slope equals the target index (O'Donnell 2016)."""
    w_norm = weights / np.sum(weights)
    mu = float(np.sum(w_norm * h))
    ranks = compute_fractional_ranks(rank_values, weights=weights, rank_order=rank_order)

    m = _canonical_ci_method(method)
    if m.startswith("extended"):
        scheme, param = "extended", v
    elif m.startswith("symmetric"):
        scheme, param = "symmetric", beta
    else:
        scheme, param = "standard", 2.0

    obs_k_bar, _, _, _ = evaluate_tie_integrated_weights(ranks, scheme=scheme, param=param)
    r_eff = 0.5 * (obs_k_bar + 1.0)
    r_mean = float(np.sum(w_norm * r_eff))
    sigma_r2 = float(np.sum(w_norm * ((r_eff - r_mean) ** 2)))

    a_min, b_max = (0.0, 1.0) if bounds is None else (float(bounds[0]), float(bounds[1]))
    if m in {"standard", "extended", "symmetric_relative"}:
        omega = 1.0 / mu
    elif m in {"generalized", "extended_generalized", "symmetric_generalized"}:
        omega = 1.0
    elif m == "modified":
        omega = 1.0 / (mu - a_min)
    elif m in {"erreygers", "symmetric"}:
        omega = 4.0 / (b_max - a_min)
    elif m == "extended_erreygers":
        c_v = (v - 1.0) * np.power(v, -v / (v - 1.0))
        omega = 1.0 / ((b_max - a_min) * c_v)
    elif m == "wagstaff":
        omega = (b_max - a_min) / ((b_max - mu) * (mu - a_min))
    elif m == "extended_wagstaff":
        q = (b_max - mu) / (b_max - a_min)
        omega = 1.0 / ((b_max - a_min) * q * (1.0 - np.power(q, v - 1.0)))
    else:
        raise ValueError(f"Unsupported method `{method}`.")

    y_star = (2.0 * sigma_r2 * omega) * h
    return y_star, r_eff


def _coerce_survey_container(
    data: Any,
    weights: str | None = None,
    strata: str | None = None,
    psu: str | None = None,
    fpc: str | None = None,
    lonely_psu: str = "remove",
) -> SurveyHealthData:
    if isinstance(data, SurveyHealthData):
        return data
    return SurveyHealthData(
        data=data,
        weights=weights,
        strata=strata,
        psu=psu,
        fpc=fpc,
        lonely_psu=lonely_psu,
    )


def concentration_index(
    data: Any,
    outcome: str | None = None,
    rank: str | None = None,
    method: str | list[str] = "standard",
    bounds: tuple[float, float] | None = None,
    v: float = 2.0,
    beta: float = 2.0,
    rank_order: str = "asc",
    strata_for_ridit: str | None = None,
    by: str | None = None,
    rank_scope: str = "within",
    vce: str = "if",
    favorable: bool | None = None,
    confidence_level: float = 0.95,
    bootstrap_reps: int = 200,
    seed: int = 42,
    weights: str | None = None,
    strata: str | None = None,
    psu: str | None = None,
    fpc: str | None = None,
    lonely_psu: str = "remove",
) -> InequalityResult:
    """Estimate rank-dependent health Concentration Indices with complex-survey inference."""
    if isinstance(data, GroupedHealthData):
        return _grouped_concentration_index(
            data,
            method=method,
            bounds=bounds,
            rank_order=rank_order,
            confidence_level=confidence_level,
        )

    if outcome is None or rank is None:
        raise ValueError("`outcome` and `rank` column names are required for microdata.")

    svy = _coerce_survey_container(
        data, weights=weights, strata=strata, psu=psu, fpc=fpc, lonely_psu=lonely_psu
    )
    df = svy.df
    for col in (outcome, rank):
        if col not in df.columns:
            raise KeyError(f"Column `{col}` not found in dataset.")
    if strata_for_ridit is not None and strata_for_ridit not in df.columns:
        raise KeyError(f"`strata_for_ridit={strata_for_ridit!r}` not found in dataset.")
    if by is not None and by not in df.columns:
        raise KeyError(f"`by={by!r}` not found in dataset.")

    methods_list = [method] if isinstance(method, str) else list(method)
    if by is not None and len(methods_list) > 1:
        raise ValueError("When `by` domain comparison is used, specify a single `method`.")

    req_cols = [outcome, rank]
    if strata_for_ridit is not None:
        req_cols.append(strata_for_ridit)
    if by is not None:
        req_cols.append(by)
    valid_mask = df[req_cols].notna().all(axis=1).to_numpy()
    if not np.any(valid_mask):
        raise ValueError("No non-missing observations available for `(outcome, rank)`.")

    h_full = np.where(valid_mask, pd.to_numeric(df[outcome], errors="coerce").fillna(0.0).to_numpy(), 0.0)
    r_extracted = to_rank_float_array(df[rank], name=rank)
    r_full = np.where(valid_mask, np.nan_to_num(r_extracted, nan=0.0), 0.0)
    w_full, st_full, psu_full, fpc_full = svy.get_design_arrays()
    ridit_strata_full = df[strata_for_ridit].to_numpy() if strata_for_ridit is not None else None

    alpha_tail = 1.0 - confidence_level
    vce_norm = vce.lower().strip()

    h_obs = h_full[valid_mask]
    eff_bounds = bounds
    for m_raw in methods_list:
        mc = _canonical_ci_method(m_raw)
        if mc in {"wagstaff", "erreygers", "extended_erreygers", "extended_wagstaff", "symmetric"}:
            if eff_bounds is None:
                if np.all((h_obs >= 0.0) & (h_obs <= 1.0)):
                    eff_bounds = (0.0, 1.0)
                else:
                    raise ValueError(
                        f"Bounded index `{m_raw}` requires explicit `bounds=(min, max)` "
                        f"when outcome lies outside [0, 1] (observed [{h_obs.min():.3g}, {h_obs.max():.3g}])."
                    )

    if by is None:
        rows: list[dict[str, Any]] = []
        psi_cols: list[np.ndarray] = []
        last_vsum: VarianceSummary | None = None

        for m_raw in methods_list:
            mc = _canonical_ci_method(m_raw)
            est, psi_sub, _ = influence_concentration_index(
                h_full[valid_mask],
                r_full[valid_mask],
                weights=w_full[valid_mask],
                method=mc,
                bounds=eff_bounds,
                v=v,
                beta=beta,
                rank_order=rank_order,
                strata_for_ridit=ridit_strata_full[valid_mask] if ridit_strata_full is not None else None,
            )
            psi_embedded = np.zeros(len(df), dtype=np.float64)
            psi_embedded[valid_mask] = psi_sub
            psi_cols.append(psi_embedded)

            vsum = _compute_single_ci_variance(
                svy=svy,
                valid_mask=valid_mask,
                h_sub=h_full[valid_mask],
                r_sub=r_full[valid_mask],
                w_sub=w_full[valid_mask],
                psi_embedded=psi_embedded,
                method=mc,
                bounds=eff_bounds,
                v=v,
                beta=beta,
                rank_order=rank_order,
                ridit_strata_sub=ridit_strata_full[valid_mask] if ridit_strata_full is not None else None,
                vce_norm=vce_norm,
                bootstrap_reps=bootstrap_reps,
                seed=seed,
            )
            last_vsum = vsum
            se_val = float(vsum.se[0])
            crit = (
                float(stats.t.ppf(1.0 - 0.5 * alpha_tail, df=vsum.df))
                if np.isfinite(vsum.df)
                else float(stats.norm.ppf(1.0 - 0.5 * alpha_tail))
            )
            ci_low = est - crit * se_val
            ci_high = est + crit * se_val
            t_stat = est / se_val if se_val > 0 else float("nan")
            pval = float(2.0 * stats.t.sf(abs(t_stat), df=vsum.df)) if np.isfinite(t_stat) else float("nan")
            deff_val = float(vsum.deff[0]) if vsum.deff is not None else float("nan")

            label = METHOD_LABELS.get(mc, mc)
            if mc.startswith("extended"):
                label = f"{label}, v = {v:g}"
            elif mc.startswith("symmetric"):
                label = f"{label}, beta = {beta:g}"

            rows.append(
                {
                    "measure": label,
                    "estimate": est,
                    "se": se_val,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "p_value": pval,
                    "n_obs": int(np.sum(valid_mask)),
                    "sum_weights": float(np.sum(w_full[valid_mask])),
                    "deff": deff_val,
                    "interpretation": interpret_gradient_sign(
                        est, ci_low, ci_high, null_value=0.0, rank_order=rank_order
                    ),
                }
            )

        joint_vcov = None
        if vce_norm == "if" and len(psi_cols) > 1:
            joint_vcov = ultimate_cluster_variance(
                psi=np.column_stack(psi_cols),
                weights=w_full,
                strata=st_full,
                psu=psu_full,
                fpc=fpc_full,
                domain_mask=valid_mask,
                lonely_psu=svy.lonely_psu,
            ).vcov
        elif last_vsum is not None:
            joint_vcov = last_vsum.vcov

        out_df = pd.DataFrame(rows)
        meta = {
            "outcome": outcome,
            "rank": rank,
            "measures": out_df["measure"].tolist(),
            "favorable": favorable,
            "rank_order": rank_order,
            "data_mode": "survey",
            "vce_method": last_vsum.vce_method if last_vsum else vce_norm,
            "n_obs": int(np.sum(valid_mask)),
            "sum_weights": float(np.sum(w_full[valid_mask])),
            "n_strata": last_vsum.n_strata if last_vsum else 1,
            "n_psu": last_vsum.n_psu if last_vsum else int(np.sum(valid_mask)),
            "df": last_vsum.df if last_vsum else None,
            "mean_deff": float(np.nanmean(out_df["deff"])) if not out_df["deff"].isna().all() else None,
            "confidence_level": confidence_level,
            "null_value": 0.0,
        }
        return InequalityResult(
            table=out_df,
            title=f"Concentration index of {outcome} ranked by {rank}",
            metadata=meta,
            vcov=joint_vcov,
        )

    # --- Unconditional Domain / Subpopulation Comparison (`by=...`) ---
    mc = _canonical_ci_method(methods_list[0])
    by_vals = df[by].loc[valid_mask]
    if isinstance(by_vals.dtype, pd.CategoricalDtype):
        domains = [c for c in by_vals.cat.categories if (by_vals == c).any()]
    else:
        domains = sorted(by_vals.unique().tolist(), key=str)

    if rank_scope not in {"within", "pooled"}:
        raise ValueError("`rank_scope` must be `'within'` or `'pooled'`.")

    pooled_ridit = None
    if rank_scope == "pooled":
        pooled_ridit = np.zeros(len(df), dtype=np.float64)
        pooled_ridit[valid_mask] = compute_fractional_ranks(
            r_full[valid_mask],
            weights=w_full[valid_mask],
            rank_order=rank_order,
            strata_for_ridit=ridit_strata_full[valid_mask] if ridit_strata_full is not None else None,
        ).ridit

    n_total = len(df)
    g_count = len(domains)
    scaled_psi_mat = np.zeros((n_total, g_count), dtype=np.float64)
    ests = np.zeros(g_count, dtype=np.float64)
    domain_n: list[int] = []
    domain_w: list[float] = []
    w_valid_total = float(np.sum(w_full[valid_mask]))

    for j, dom in enumerate(domains):
        d_mask = valid_mask & (df[by].to_numpy() == dom)
        n_d = int(np.sum(d_mask))
        w_d = float(np.sum(w_full[d_mask]))
        domain_n.append(n_d)
        domain_w.append(w_d)

        r_input = pooled_ridit[d_mask] if pooled_ridit is not None else r_full[d_mask]
        est_d, psi_d, _ = influence_concentration_index(
            h_full[d_mask],
            r_input,
            weights=w_full[d_mask],
            method=mc,
            bounds=eff_bounds,
            v=v,
            beta=beta,
            rank_order="asc" if pooled_ridit is not None else rank_order,
            strata_for_ridit=(
                ridit_strata_full[d_mask]
                if (ridit_strata_full is not None and pooled_ridit is None)
                else None
            ),
        )
        ests[j] = est_d
        scaled_psi_mat[d_mask, j] = (w_valid_total / w_d) * psi_d

    joint_vsum = ultimate_cluster_variance(
        psi=scaled_psi_mat,
        weights=w_full,
        strata=st_full,
        psu=psu_full,
        fpc=fpc_full,
        domain_mask=valid_mask,
        lonely_psu=svy.lonely_psu,
    )
    crit = float(stats.t.ppf(1.0 - 0.5 * alpha_tail, df=joint_vsum.df))

    rows_dom: list[dict[str, Any]] = []
    small_cells = 0
    label = METHOD_LABELS.get(mc, mc)
    for j, dom in enumerate(domains):
        if domain_n[j] < 25:
            small_cells += 1
        se_j = float(joint_vsum.se[j])
        ci_l = float(ests[j] - crit * se_j)
        ci_h = float(ests[j] + crit * se_j)
        t_j = float(ests[j] / se_j) if se_j > 0 else float("nan")
        p_j = float(2.0 * stats.t.sf(abs(t_j), df=joint_vsum.df)) if np.isfinite(t_j) else float("nan")
        rows_dom.append(
            {
                "measure": label,
                "domain": str(dom),
                "estimate": float(ests[j]),
                "se": se_j,
                "ci_low": ci_l,
                "ci_high": ci_h,
                "p_value": p_j,
                "n_obs": domain_n[j],
                "sum_weights": domain_w[j],
                "deff": float(joint_vsum.deff[j]) if joint_vsum.deff is not None else float("nan"),
                "interpretation": interpret_gradient_sign(
                    float(ests[j]), ci_l, ci_h, null_value=0.0, rank_order=rank_order
                ),
            }
        )

    comp_test = None
    if g_count >= 2:
        C_mat = np.zeros((g_count - 1, g_count), dtype=np.float64)
        for r_idx in range(g_count - 1):
            C_mat[r_idx, 0] = 1.0
            C_mat[r_idx, r_idx + 1] = -1.0
        diff_vec = C_mat @ ests
        cov_diff = C_mat @ joint_vsum.vcov @ C_mat.T
        cov_inv = linalg.pinvh(cov_diff)
        chi2_val = float(diff_vec.T @ cov_inv @ diff_vec)
        f_val = chi2_val / float(g_count - 1)
        p_f = float(stats.f.sf(f_val, dfn=g_count - 1, dfd=max(joint_vsum.df, 1.0)))
        comp_test = {
            "stat_name": f"F({g_count - 1}, {int(joint_vsum.df)})",
            "statistic": f_val,
            "p_value": p_f,
            "z_diff": float(diff_vec[0] / np.sqrt(max(cov_diff[0, 0], 1e-30))) if g_count == 2 else None,
        }

    out_dom_df = pd.DataFrame(rows_dom)
    meta_dom = {
        "outcome": outcome,
        "rank": rank,
        "dimension": by,
        "measures": [label],
        "favorable": favorable,
        "rank_order": rank_order,
        "data_mode": "survey",
        "vce_method": joint_vsum.vce_method,
        "n_obs": int(np.sum(valid_mask)),
        "sum_weights": w_valid_total,
        "n_strata": joint_vsum.n_strata,
        "n_psu": joint_vsum.n_psu,
        "df": joint_vsum.df,
        "mean_deff": float(np.nanmean(out_dom_df["deff"])),
        "small_cells_under_25": small_cells,
        "confidence_level": confidence_level,
        "null_value": 0.0,
    }
    return InequalityResult(
        table=out_dom_df,
        title=f"{label} of {outcome} by {by}",
        metadata=meta_dom,
        comparison_test=comp_test,
        vcov=joint_vsum.vcov,
    )


def _compute_single_ci_variance(
    svy: SurveyHealthData,
    valid_mask: np.ndarray,
    h_sub: np.ndarray,
    r_sub: np.ndarray,
    w_sub: np.ndarray,
    psi_embedded: np.ndarray,
    method: str,
    bounds: tuple[float, float] | None,
    v: float,
    beta: float,
    rank_order: str,
    ridit_strata_sub: np.ndarray | None,
    vce_norm: str,
    bootstrap_reps: int,
    seed: int,
) -> VarianceSummary:
    w_full, st_full, psu_full, fpc_full = svy.get_design_arrays()

    if vce_norm == "if":
        return ultimate_cluster_variance(
            psi=psi_embedded,
            weights=w_full,
            strata=st_full,
            psu=psu_full,
            fpc=fpc_full,
            domain_mask=valid_mask,
            lonely_psu=svy.lonely_psu,
        )

    if vce_norm in {"convenient", "newey"}:
        y_star, r_eff = _transformed_y_for_convenient_reg(
            h_sub, w_sub, method, bounds, v, beta, r_sub, rank_order
        )
        st_sub = st_full[valid_mask] if st_full is not None else None
        psu_sub = psu_full[valid_mask] if psu_full is not None else None
        fpc_sub = fpc_full[valid_mask] if fpc_full is not None else None
        return convenient_regression_se(
            y_star=y_star,
            ridit=r_eff,
            weights=w_sub,
            strata=st_sub,
            psu=psu_sub,
            fpc=fpc_sub,
            vce=vce_norm,
            lonely_psu=svy.lonely_psu,
        )

    if vce_norm == "replicate":
        if not svy.rep_weights:
            raise ValueError("`vce='replicate'` requested, but `SurveyHealthData` has no `rep_weights`.")
        rep_mat = svy.df.loc[valid_mask, svy.rep_weights].to_numpy(dtype=np.float64)
        return replicate_weights_variance(
            estimator_fn=lambda w_r: influence_concentration_index(
                h_sub,
                r_sub,
                weights=w_r,
                method=method,
                bounds=bounds,
                v=v,
                beta=beta,
                rank_order=rank_order,
                strata_for_ridit=ridit_strata_sub,
            )[0],
            full_weights=w_sub,
            rep_weights=rep_mat,
            rep_type=svy.rep_type,
            fay_rho=svy.fay_rho,
        )

    if vce_norm == "bootstrap":
        st_sub = st_full[valid_mask] if st_full is not None else None
        psu_sub = psu_full[valid_mask] if psu_full is not None else None
        vsum, _ = rao_wu_survey_bootstrap(
            estimator_fn=lambda w_b: influence_concentration_index(
                h_sub,
                r_sub,
                weights=w_b,
                method=method,
                bounds=bounds,
                v=v,
                beta=beta,
                rank_order=rank_order,
                strata_for_ridit=ridit_strata_sub,
            )[0],
            weights=w_sub,
            strata=st_sub,
            psu=psu_sub,
            n_boot=bootstrap_reps,
            seed=seed,
        )
        return vsum

    raise ValueError(
        f"Unsupported `vce={vce_norm!r}`. Choose `'if'`, `'convenient'`, `'newey'`, `'replicate'`, or `'bootstrap'`."
    )


def _grouped_concentration_index(
    gdata: GroupedHealthData,
    method: str | list[str] = "standard",
    bounds: tuple[float, float] | None = None,
    rank_order: str = "asc",
    confidence_level: float = 0.95,
) -> InequalityResult:
    """Estimate Concentration Indices from disaggregated subgroup tables (WHO HEAT / `concindc`)."""
    if not gdata.ordered:
        raise ValueError(
            "Concentration indices require an ordered dimension (`GroupedHealthData(..., ordered=True)`)."
        )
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
    p_j = pop_j / np.sum(pop_j)
    idx_order = np.arange(len(df), dtype=np.float64)
    ranks = compute_fractional_ranks(idx_order, weights=p_j, rank_order=rank_order)
    r_j = ranks.ridit
    mu = float(np.sum(p_j * y_j))

    k_j = 2.0 * r_j - 1.0
    aci = float(np.sum(p_j * k_j * y_j))
    grad_aci = p_j * k_j

    methods_list = [method] if isinstance(method, str) else list(method)
    eff_bounds = bounds if bounds is not None else (0.0, gdata.scale)
    z_crit = float(stats.norm.ppf(1.0 - 0.5 * (1.0 - confidence_level)))
    rows: list[dict[str, Any]] = []

    for m_raw in methods_list:
        mc = _canonical_ci_method(m_raw)
        if mc == "generalized":
            est = aci
            grad = grad_aci
        elif mc == "standard":
            est = aci / mu
            grad = (grad_aci * mu - aci * p_j) / (mu * mu)
        elif mc == "erreygers":
            a_min, b_max = eff_bounds
            est = 4.0 * aci / (b_max - a_min)
            grad = 4.0 * grad_aci / (b_max - a_min)
        elif mc == "wagstaff":
            a_min, b_max = eff_bounds
            denom = (b_max - mu) * (mu - a_min)
            omega = (b_max - a_min) / denom
            d_omega = -(b_max - a_min) * (b_max + a_min - 2.0 * mu) / (denom * denom)
            est = omega * aci
            grad = omega * grad_aci + d_omega * aci * p_j
        else:
            raise ValueError(
                f"Grouped table mode supports `'standard'`, `'generalized'`, `'wagstaff'`, and `'erreygers'`, got `{m_raw}`."
            )

        se_est = float(np.sqrt(np.sum((grad * se_j) ** 2)))
        ci_l = est - z_crit * se_est
        ci_h = est + z_crit * se_est
        z_val = est / se_est if se_est > 0 else float("nan")
        pval = float(2.0 * stats.norm.sf(abs(z_val))) if np.isfinite(z_val) else float("nan")
        label = METHOD_LABELS.get(mc, mc)
        rows.append(
            {
                "measure": label,
                "estimate": est,
                "se": se_est,
                "ci_low": ci_l,
                "ci_high": ci_h,
                "p_value": pval,
                "n_obs": len(df),
                "sum_weights": float(np.sum(pop_j)),
                "interpretation": interpret_gradient_sign(
                    est, ci_l, ci_h, null_value=0.0, rank_order=rank_order
                ),
            }
        )

    out_df = pd.DataFrame(rows)
    return InequalityResult(
        table=out_df,
        title=f"Concentration index by {gdata.subgroup}",
        metadata={
            "outcome": gdata.estimate,
            "dimension": gdata.subgroup,
            "measures": out_df["measure"].tolist(),
            "favorable": gdata.favorable,
            "rank_order": rank_order,
            "data_mode": "grouped",
            "vce_method": "delta_mc",
            "confidence_level": confidence_level,
            "null_value": 0.0,
        },
    )


def concentration_curve(
    data: Any,
    outcome: str,
    rank: str | None = None,
    curve_type: str = "relative",
    n_grid: int = 21,
    grid: np.ndarray | None = None,
    by: str | None = None,
    rank_order: str = "asc",
    simultaneous_bands: bool = False,
    confidence_level: float = 0.95,
    weights: str | None = None,
    strata: str | None = None,
    psu: str | None = None,
    fpc: str | None = None,
    lonely_psu: str = "remove",
) -> CurveResult:
    """Estimate Concentration or Lorenz Curve ordinates with survey-linearized confidence bands."""
    svy = _coerce_survey_container(
        data, weights=weights, strata=strata, psu=psu, fpc=fpc, lonely_psu=lonely_psu
    )
    df = svy.df
    if outcome not in df.columns:
        raise KeyError(f"`outcome={outcome!r}` not found in dataset.")
    if rank is not None and rank not in df.columns:
        raise KeyError(f"`rank={rank!r}` not found in dataset.")
    if by is not None and by not in df.columns:
        raise KeyError(f"`by={by!r}` not found in dataset.")

    req = [outcome] + ([rank] if rank is not None else []) + ([by] if by is not None else [])
    valid = df[req].notna().all(axis=1).to_numpy()
    if not np.any(valid):
        raise ValueError("No non-missing observations for curve estimation.")

    h_full = np.where(valid, pd.to_numeric(df[outcome], errors="coerce").fillna(0.0).to_numpy(), 0.0)
    r_full = (
        np.where(valid, np.nan_to_num(to_rank_float_array(df[rank], name=rank), nan=0.0), 0.0)
        if rank is not None
        else h_full
    )
    w_full, st_full, psu_full, fpc_full = svy.get_design_arrays()

    p_eval = np.linspace(0.0, 1.0, n_grid) if grid is None else np.asarray(grid, dtype=np.float64)
    alpha_tail = 1.0 - confidence_level

    groups: list[tuple[str, np.ndarray]]
    if by is None:
        groups = [("Overall", valid)]
    else:
        by_sub = df[by].loc[valid]
        doms = (
            [c for c in by_sub.cat.categories if (by_sub == c).any()]
            if isinstance(by_sub.dtype, pd.CategoricalDtype)
            else sorted(by_sub.unique().tolist(), key=str)
        )
        groups = [(str(d), valid & (df[by].to_numpy() == d)) for d in doms]

    rows: list[dict[str, Any]] = []
    vcov_dict: dict[str, np.ndarray] = {}

    for grp_label, d_mask in groups:
        p_out, ords, psi_sub = influence_curve_ordinates(
            h=h_full[d_mask],
            rank_values=r_full[d_mask] if rank is not None else None,
            weights=w_full[d_mask],
            grid=p_eval,
            curve_type=curve_type,
            rank_order=rank_order,
        )
        psi_full = np.zeros((len(df), len(p_out)), dtype=np.float64)
        psi_full[d_mask, :] = psi_sub

        vsum = ultimate_cluster_variance(
            psi=psi_full,
            weights=w_full,
            strata=st_full,
            psu=psu_full,
            fpc=fpc_full,
            domain_mask=d_mask,
            lonely_psu=svy.lonely_psu,
        )
        vcov_dict[grp_label] = vsum.vcov

        interior_k = max(int(np.sum((p_out > 0.0) & (p_out < 1.0))), 1)
        eff_alpha = (1.0 - (1.0 - alpha_tail) ** (1.0 / interior_k)) if simultaneous_bands else alpha_tail
        crit = float(stats.t.ppf(1.0 - 0.5 * eff_alpha, df=vsum.df))

        for k_idx, p_val in enumerate(p_out):
            se_k = float(vsum.se[k_idx])
            est_k = float(ords[k_idx])
            ci_l = est_k - crit * se_k
            ci_h = est_k + crit * se_k
            if curve_type == "relative":
                ci_l = float(np.clip(ci_l, 0.0, 1.0)) if p_val in (0.0, 1.0) else ci_l
                ci_h = float(np.clip(ci_h, 0.0, 1.0)) if p_val in (0.0, 1.0) else ci_h
            row_item: dict[str, Any] = {
                "p": float(p_val),
                "ordinate": est_k,
                "se": se_k,
                "ci_low": ci_l,
                "ci_high": ci_h,
                "equality_line": (
                    float(p_val)
                    if curve_type == "relative"
                    else (
                        float(p_val * np.average(h_full[d_mask], weights=w_full[d_mask]))
                        if curve_type == "generalized"
                        else 0.0
                    )
                ),
            }
            if by is not None:
                row_item = {"domain": grp_label, **row_item}
            rows.append(row_item)

    kind = "concentration" if rank is not None else "lorenz"
    title = (
        f"Concentration curve of {outcome} by {rank}"
        if rank is not None
        else f"Lorenz curve of {outcome}"
    )
    return CurveResult(
        ordinates=pd.DataFrame(rows),
        curve_kind=kind,
        curve_type=curve_type.lower().strip(),
        title=title,
        metadata={
            "outcome": outcome,
            "rank": rank,
            "by": by,
            "rank_order": rank_order,
            "simultaneous_bands": simultaneous_bands,
            "confidence_level": confidence_level,
        },
        vcov=vcov_dict,
    )


def survey_mean(
    data: Any,
    outcome: str,
    by: str | None = None,
    scale: float = 1.0,
    logit_ci_for_proportions: bool = True,
    confidence_level: float = 0.95,
    weights: str | None = None,
    strata: str | None = None,
    psu: str | None = None,
    fpc: str | None = None,
    lonely_psu: str = "remove",
) -> InequalityResult:
    """Design-based complex-survey mean / prevalence (`svy: mean` / `svy: proportion` / `svy: tab`).

    Reports point estimate, linearized SE, 95% CI (logit-transformed for proportions in `(0, 1)`
    when `logit_ci_for_proportions=True`, matching Stata `svy: tab ..., percent ci`), Coefficient
    of Variation (`cv_pct`), sample `n_obs`, weighted population, and `DEFF`.
    """
    from scipy import special

    svy = _coerce_survey_container(
        data, weights=weights, strata=strata, psu=psu, fpc=fpc, lonely_psu=lonely_psu
    )
    df = svy.df
    if outcome not in df.columns:
        raise KeyError(f"`outcome={outcome!r}` not found in dataset.")
    if by is not None and by not in df.columns:
        raise KeyError(f"`by={by!r}` not found in dataset.")

    req = [outcome] + ([by] if by is not None else [])
    valid = df[req].notna().all(axis=1).to_numpy()
    y_raw = np.where(valid, pd.to_numeric(df[outcome], errors="coerce").fillna(0.0).to_numpy(), 0.0)
    is_prop = bool(np.all((y_raw[valid] >= 0.0) & (y_raw[valid] <= 1.0)))

    w_full, st_full, psu_full, fpc_full = svy.get_design_arrays()
    w_valid_total = float(np.sum(w_full[valid]))

    if by is None:
        domains = [("Overall", valid)]
    else:
        by_s = df.loc[valid, by]
        dom_vals = (
            [c for c in by_s.cat.categories if (by_s == c).any()]
            if isinstance(by_s.dtype, pd.CategoricalDtype)
            else sorted(by_s.unique().tolist(), key=lambda x: (float(x) if isinstance(x, (int, float, np.number)) else str(x)))
        )
        domains = [(str(d), valid & (df[by].to_numpy() == d)) for d in dom_vals]

    g_len = len(domains)
    psi_mat = np.zeros((len(df), g_len), dtype=np.float64)
    ests_raw = np.zeros(g_len, dtype=np.float64)
    n_list: list[int] = []
    w_list: list[float] = []

    for j, (_, d_mask) in enumerate(domains):
        n_d = int(np.sum(d_mask))
        w_d = float(np.sum(w_full[d_mask]))
        mu_d = float(np.sum(w_full[d_mask] * y_raw[d_mask]) / w_d)
        ests_raw[j] = mu_d
        n_list.append(n_d)
        w_list.append(w_d)
        psi_mat[d_mask, j] = (w_valid_total / w_d) * (y_raw[d_mask] - mu_d)

    vsum = ultimate_cluster_variance(
        psi=psi_mat,
        weights=w_full,
        strata=st_full,
        psu=psu_full,
        fpc=fpc_full,
        domain_mask=valid,
        lonely_psu=svy.lonely_psu,
    )
    crit = float(stats.t.ppf(1.0 - 0.5 * (1.0 - confidence_level), df=vsum.df))

    rows: list[dict[str, Any]] = []
    for j, (dom_lbl, _) in enumerate(domains):
        p_j = float(ests_raw[j])
        se_raw = float(vsum.se[j])
        est_scaled = p_j * scale
        se_scaled = se_raw * scale
        cv_pct = (se_raw / abs(p_j) * 100.0) if abs(p_j) > 1e-15 else float("nan")

        if is_prop and logit_ci_for_proportions and 0.0 < p_j < 1.0 and se_raw > 0.0:
            se_logit = se_raw / (p_j * (1.0 - p_j))
            logit_p = float(special.logit(p_j))
            ci_l = float(special.expit(logit_p - crit * se_logit)) * scale
            ci_h = float(special.expit(logit_p + crit * se_logit)) * scale
        else:
            ci_l = est_scaled - crit * se_scaled
            ci_h = est_scaled + crit * se_scaled

        m_lbl = "Percentage" if (is_prop and np.isclose(scale, 100.0)) else ("Proportion" if (is_prop and np.isclose(scale, 1.0)) else "Mean")
        row: dict[str, Any] = {
            "measure": m_lbl,
            "estimate": est_scaled,
            "se": se_scaled,
            "ci_low": ci_l,
            "ci_high": ci_h,
            "cv_pct": cv_pct,
            "n_obs": n_list[j],
            "sum_weights": w_list[j],
            "deff": float(vsum.deff[j]) if vsum.deff is not None else float("nan"),
        }
        if by is not None:
            row = {"measure": row["measure"], "domain": dom_lbl, **{k: v for k, v in row.items() if k != "measure"}}
        rows.append(row)

    return InequalityResult(
        table=pd.DataFrame(rows),
        title=f"Survey estimate of {outcome}" + (f" by {by}" if by else ""),
        metadata={
            "outcome": outcome,
            "dimension": by or "Overall",
            "measures": [f"Survey estimate of {outcome}"],
            "data_mode": "survey",
            "vce_method": "if",
            "n_obs": int(np.sum(valid)),
            "sum_weights": w_valid_total,
            "n_strata": vsum.n_strata,
            "n_psu": vsum.n_psu,
            "df": vsum.df,
            "confidence_level": confidence_level,
        },
        vcov=vsum.vcov * (scale * scale),
    )
