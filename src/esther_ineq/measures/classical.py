"""Classical univariate inequality indices & subgroup decompositions (`Gini`, `S-Gini`, `Atkinson`, `GE`, `Palma`, `S80/S20`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from esther_ineq.core.containers import SurveyHealthData
from esther_ineq.core.influence import (
    influence_atkinson,
    influence_concentration_index,
    influence_curve_ordinates,
    influence_generalized_entropy,
)
from esther_ineq.core.results import DecompositionResult, InequalityResult
from esther_ineq.core.variance import rao_wu_survey_bootstrap, ultimate_cluster_variance
from esther_ineq.measures.concentration import _coerce_survey_container


def classical_inequality(
    data: Any,
    outcome: str,
    indices: list[str] | None = None,
    atkinson_eps: float | list[float] = 1.0,
    ge_alpha: float | list[float] = (0.0, 1.0),
    sgini_v: float = 2.0,
    confidence_level: float = 0.95,
    weights: str | None = None,
    strata: str | None = None,
    psu: str | None = None,
    fpc: str | None = None,
    lonely_psu: str = "remove",
) -> InequalityResult:
    """Estimate classical inequality indices (`Gini`, `S-Gini`, `Atkinson`, `GE`, `Palma`, `S80/S20`) with survey SEs."""
    svy = _coerce_survey_container(
        data, weights=weights, strata=strata, psu=psu, fpc=fpc, lonely_psu=lonely_psu
    )
    df = svy.df
    if outcome not in df.columns:
        raise KeyError(f"`outcome={outcome!r}` not found in dataset.")

    valid = df[[outcome]].notna().all(axis=1).to_numpy()
    y_sub = pd.to_numeric(df.loc[valid, outcome], errors="coerce").to_numpy(dtype=np.float64)
    w_full, st_full, psu_full, fpc_full = svy.get_design_arrays()
    w_sub = w_full[valid]

    req_indices = [s.lower().strip() for s in (indices or ["gini", "atkinson", "ge", "palma", "s80s20"])]
    eps_list = [float(atkinson_eps)] if isinstance(atkinson_eps, (int, float)) else [float(x) for x in atkinson_eps]
    alpha_list = [float(ge_alpha)] if isinstance(ge_alpha, (int, float)) else [float(x) for x in ge_alpha]

    names: list[str] = []
    ests: list[float] = []
    psi_list: list[np.ndarray] = []

    for idx_name in req_indices:
        if idx_name == "gini":
            est_g, psi_g, _ = influence_concentration_index(
                y_sub, y_sub, weights=w_sub, method="standard", rank_order="asc"
            )
            names.append("Gini coefficient")
            ests.append(est_g)
            psi_list.append(psi_g)
        elif idx_name in {"sgini", "s-gini"}:
            est_sg, psi_sg, _ = influence_concentration_index(
                y_sub, y_sub, weights=w_sub, method="extended", v=sgini_v, rank_order="asc"
            )
            names.append(f"S-Gini index, v = {sgini_v:g}")
            ests.append(est_sg)
            psi_list.append(psi_sg)
        elif idx_name == "atkinson":
            for eps in eps_list:
                est_a, psi_a, ede_a = influence_atkinson(y_sub, weights=w_sub, epsilon=eps)
                names.append(f"Atkinson index, epsilon = {eps:g}")
                ests.append(est_a)
                psi_list.append(psi_a)
                mu_y = float(np.average(y_sub, weights=w_sub))
                psi_ede = (1.0 - est_a) * (y_sub - mu_y) - mu_y * psi_a
                names.append(f"Atkinson equally distributed equivalent, epsilon = {eps:g}")
                ests.append(ede_a)
                psi_list.append(psi_ede)
        elif idx_name in {"ge", "theil", "mld"}:
            target_alphas = (
                [1.0] if idx_name == "theil" else ([0.0] if idx_name == "mld" else alpha_list)
            )
            for al in target_alphas:
                est_ge, psi_ge = influence_generalized_entropy(y_sub, weights=w_sub, alpha=al)
                lbl = (
                    "Mean log deviation"
                    if np.isclose(al, 0.0)
                    else ("Theil index" if np.isclose(al, 1.0) else f"Generalized entropy, alpha = {al:g}")
                )
                names.append(lbl)
                ests.append(est_ge)
                psi_list.append(psi_ge)
        elif idx_name == "palma":
            _, ords, psi_o = influence_curve_ordinates(
                y_sub, None, weights=w_sub, grid=np.array([0.4, 0.9]), curve_type="relative"
            )
            s_bot40 = float(ords[0])
            s_top10 = float(1.0 - ords[1])
            if s_bot40 <= 1e-15:
                raise ValueError("Bottom 40% share is zero; Palma ratio is undefined.")
            palma = s_top10 / s_bot40
            psi_palma = (-psi_o[:, 1] * s_bot40 - s_top10 * psi_o[:, 0]) / (s_bot40**2)
            names.append("Palma ratio")
            ests.append(palma)
            psi_list.append(psi_palma)
        elif idx_name in {"s80s20", "qsr"}:
            _, ords, psi_o = influence_curve_ordinates(
                y_sub, None, weights=w_sub, grid=np.array([0.2, 0.8]), curve_type="relative"
            )
            s_bot20 = float(ords[0])
            s_top20 = float(1.0 - ords[1])
            if s_bot20 <= 1e-15:
                raise ValueError("Bottom 20% share is zero; S80/S20 ratio is undefined.")
            qsr = s_top20 / s_bot20
            psi_qsr = (-psi_o[:, 1] * s_bot20 - s_top20 * psi_o[:, 0]) / (s_bot20**2)
            names.append("Quintile share ratio S80/S20")
            ests.append(qsr)
            psi_list.append(psi_qsr)
        else:
            raise ValueError(
                f"Unknown classical index `{idx_name}`. Choose from `'gini'`, `'sgini'`, `'atkinson'`, `'ge'`, `'theil'`, `'mld'`, `'palma'`, `'s80s20'`."
            )

    psi_full = np.zeros((len(df), len(psi_list)), dtype=np.float64)
    psi_full[valid, :] = np.column_stack(psi_list)
    vsum = ultimate_cluster_variance(
        psi=psi_full,
        weights=w_full,
        strata=st_full,
        psu=psu_full,
        fpc=fpc_full,
        domain_mask=valid,
        lonely_psu=svy.lonely_psu,
    )

    crit = float(stats.t.ppf(1.0 - 0.5 * (1.0 - confidence_level), df=vsum.df))
    rows: list[dict[str, Any]] = []
    for k_idx, m_label in enumerate(names):
        se_k = float(vsum.se[k_idx])
        est_k = float(ests[k_idx])
        rows.append(
            {
                "measure": m_label,
                "estimate": est_k,
                "se": se_k,
                "ci_low": est_k - crit * se_k,
                "ci_high": est_k + crit * se_k,
                "n_obs": int(np.sum(valid)),
                "sum_weights": float(np.sum(w_sub)),
                "deff": float(vsum.deff[k_idx]) if vsum.deff is not None else float("nan"),
            }
        )

    out_df = pd.DataFrame(rows)
    return InequalityResult(
        table=out_df,
        title=f"Univariate inequality indices of {outcome}",
        metadata={
            "outcome": outcome,
            "dimension": outcome,
            "measures": names,
            "data_mode": "survey",
            "vce_method": "if",
            "n_obs": int(np.sum(valid)),
            "sum_weights": float(np.sum(w_sub)),
            "n_strata": vsum.n_strata,
            "n_psu": vsum.n_psu,
            "df": vsum.df,
            "mean_deff": float(np.nanmean(out_df["deff"])),
            "confidence_level": confidence_level,
        },
        vcov=vsum.vcov,
    )


def decompose_subgroup_ge(
    data: Any,
    outcome: str,
    by: str,
    alpha: float = 1.0,
    bootstrap_reps: int = 200,
    confidence_level: float = 0.95,
    seed: int = 42,
    weights: str | None = None,
    strata: str | None = None,
    psu: str | None = None,
    fpc: str | None = None,
) -> DecompositionResult:
    """Shorrocks (1980, 1984) / Jenkins (`ineqdeco`) exact Between- and Within-Group GE decomposition with survey bootstrap SEs."""
    svy = _coerce_survey_container(data, weights=weights, strata=strata, psu=psu, fpc=fpc)
    df = svy.df
    for col in (outcome, by):
        if col not in df.columns:
            raise KeyError(f"`{col}` not found in dataset.")

    valid = df[[outcome, by]].notna().all(axis=1).to_numpy()
    y_sub = pd.to_numeric(df.loc[valid, outcome], errors="coerce").to_numpy(dtype=np.float64)
    g_sub = df.loc[valid, by].astype(str).to_numpy()
    w_full, st_full, psu_full, _ = svy.get_design_arrays()
    w_sub = w_full[valid]
    groups = sorted(np.unique(g_sub).tolist())

    def _eval_decomp(w_vec: np.ndarray) -> np.ndarray:
        w_tot = float(np.sum(w_vec))
        mu_tot = float(np.sum(w_vec * y_sub) / w_tot)
        ge_tot, _ = influence_generalized_entropy(y_sub, weights=w_vec, alpha=alpha)

        ge_within = 0.0
        v_g_arr = np.zeros(len(groups), dtype=np.float64)
        mu_g_arr = np.zeros(len(groups), dtype=np.float64)
        ge_g_arr = np.zeros(len(groups), dtype=np.float64)

        for idx_g, grp in enumerate(groups):
            m_g = g_sub == grp
            w_g = w_vec[m_g]
            v_g = float(np.sum(w_g) / w_tot)
            mu_g = float(np.sum(w_g * y_sub[m_g]) / np.sum(w_g))
            s_g = v_g * (mu_g / mu_tot)
            ge_g, _ = influence_generalized_entropy(y_sub[m_g], weights=w_g, alpha=alpha)
            weight_factor = (v_g ** (1.0 - alpha)) * (s_g**alpha)
            ge_within += weight_factor * ge_g
            v_g_arr[idx_g] = v_g
            mu_g_arr[idx_g] = mu_g
            ge_g_arr[idx_g] = ge_g

        ge_between, _ = influence_generalized_entropy(mu_g_arr, weights=v_g_arr, alpha=alpha)
        return np.array([ge_tot, ge_within, ge_between, *ge_g_arr], dtype=np.float64)

    pt = _eval_decomp(w_sub)
    se_vec = np.full_like(pt, np.nan)
    if bootstrap_reps and bootstrap_reps >= 10:
        vsum, _ = rao_wu_survey_bootstrap(
            estimator_fn=_eval_decomp,
            weights=w_sub,
            strata=st_full[valid] if st_full is not None else None,
            psu=psu_full[valid] if psu_full is not None else None,
            n_boot=bootstrap_reps,
            seed=seed,
        )
        se_vec = vsum.se

    z_crit = float(stats.norm.ppf(1.0 - 0.5 * (1.0 - confidence_level)))
    ge_total = float(pt[0])
    comp_rows = [
        {
            "factor": "Within-group inequality",
            "contribution": float(pt[1]),
            "pct_share": (float(pt[1]) / ge_total * 100.0) if ge_total > 0 else 0.0,
            "se": float(se_vec[1]),
            "ci_low": float(pt[1] - z_crit * se_vec[1]),
            "ci_high": float(pt[1] + z_crit * se_vec[1]),
        },
        {
            "factor": "Between-group inequality",
            "contribution": float(pt[2]),
            "pct_share": (float(pt[2]) / ge_total * 100.0) if ge_total > 0 else 0.0,
            "se": float(se_vec[2]),
            "ci_low": float(pt[2] - z_crit * se_vec[2]),
            "ci_high": float(pt[2] + z_crit * se_vec[2]),
        },
    ]
    grp_rows = [
        {
            "subgroup": grp,
            "ge_subgroup": float(pt[3 + j]),
            "se": float(se_vec[3 + j]),
        }
        for j, grp in enumerate(groups)
    ]

    return DecompositionResult(
        contributions=pd.DataFrame(comp_rows),
        overall_summary=pd.DataFrame(
            [
                {
                    "metric": f"Total generalized entropy, alpha = {alpha:g}",
                    "estimate": ge_total,
                    "se": float(se_vec[0]),
                },
                *[{"metric": f"Subgroup {r['subgroup']}", "estimate": r["ge_subgroup"], "se": r["se"]} for r in grp_rows],
            ]
        ),
        title=f"Generalized entropy subgroup decomposition of {outcome} by {by}",
        metadata={
            "outcome": outcome,
            "dimension": by,
            "measures": [f"Generalized entropy subgroup decomposition, alpha = {alpha:g}"],
            "data_mode": "survey",
            "vce_method": "bootstrap",
            "n_obs": int(np.sum(valid)),
            "sum_weights": float(np.sum(w_sub)),
            "confidence_level": confidence_level,
        },
    )
