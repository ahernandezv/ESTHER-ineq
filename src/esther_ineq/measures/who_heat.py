"""Complete Suite of all 21 WHO Health Inequality Monitor (`healthequal` / HEAT) Summary Measures.

Supports both Disaggregated Subgroup Tables (`GroupedHealthData`) and Complex Survey
Microdata (`SurveyHealthData` / `DataFrame`), covering all 21 official WHO codes:
  1. `d`      : Difference
  2. `r`      : Ratio
  3. `par`    : Population Attributable Risk (`parisk`)
  4. `paf`    : Population Attributable Fraction
  5. `aci`    : Absolute Concentration Index
  6. `rci`    : Relative Concentration Index (x 100 per WHO HEAT convention, or raw)
  7. `sii`    : Slope Index of Inequality
  8. `rii`    : Relative Index of Inequality
  9. `bgv`    : Between-Group Variance
 10. `bgsd`   : Between-Group Standard Deviation
 11. `covar`  : Coefficient of Variation (Between-Group, x 100)
 12. `mdmw`   : Mean Difference from Mean (Weighted)
 13. `mdmu`   : Mean Difference from Mean (Unweighted)
 14. `mdbw`   : Mean Difference from Best-Performing Subgroup (Weighted)
 15. `mdbu`   : Mean Difference from Best-Performing Subgroup (Unweighted)
 16. `mdrw`   : Mean Difference from Reference Subgroup (Weighted)
 17. `mdru`   : Mean Difference from Reference Subgroup (Unweighted)
 18. `idisw`  : Index of Disparity (Weighted, %)
 19. `idisu`  : Index of Disparity (Unweighted, Keppel %)
 20. `ti`     : Theil Index (Between-Group, x 1000 per WHO HEAT or raw)
 21. `mld`    : Mean Log Deviation (Between-Group, x 1000 per WHO HEAT or raw)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from esther_ineq._dataframe import to_clean_float_array
from esther_ineq.core.containers import GroupedHealthData, SurveyHealthData
from esther_ineq.core.results import InequalityResult
from esther_ineq.core.variance import grouped_monte_carlo_ci, ultimate_cluster_variance
from esther_ineq.measures.concentration import _coerce_survey_container, concentration_index
from esther_ineq.measures.sii_rii import sii_rii

ALL_ORDERED_MEASURES = [
    "d",
    "r",
    "par",
    "paf",
    "aci",
    "rci",
    "sii",
    "rii",
    "bgv",
    "bgsd",
    "covar",
    "mdmw",
    "mdmu",
    "mdbw",
    "mdbu",
    "mdrw",
    "mdru",
    "idisw",
    "idisu",
    "ti",
    "mld",
]

ALL_UNORDERED_MEASURES = [
    "d",
    "r",
    "par",
    "paf",
    "bgv",
    "bgsd",
    "covar",
    "mdmw",
    "mdmu",
    "mdbw",
    "mdbu",
    "mdrw",
    "mdru",
    "idisw",
    "idisu",
    "ti",
    "mld",
]

WHO_MEASURE_NAMES: dict[str, str] = {
    "d": "Difference",
    "r": "Ratio",
    "par": "Population attributable risk",
    "paf": "Population attributable fraction (%)",
    "aci": "Absolute concentration index",
    "rci": "Relative concentration index (%)",
    "sii": "Slope index of inequality",
    "rii": "Relative index of inequality",
    "bgv": "Between-group variance",
    "bgsd": "Between-group standard deviation",
    "covar": "Between-group coefficient of variation (%)",
    "mdmw": "Weighted mean difference from mean",
    "mdmu": "Unweighted mean difference from mean",
    "mdbw": "Weighted mean difference from best subgroup",
    "mdbu": "Unweighted mean difference from best subgroup",
    "mdrw": "Weighted mean difference from reference subgroup",
    "mdru": "Unweighted mean difference from reference subgroup",
    "idisw": "Weighted index of disparity (%)",
    "idisu": "Unweighted index of disparity (%)",
    "ti": "Theil index (per 1,000)",
    "mld": "Mean log deviation (per 1,000)",
}

POLARITY_REQUIRED_MEASURES = {"d", "r", "par", "paf", "mdbw", "mdbu", "idisw", "idisu"}


def _normalize_measure_code(code: str) -> str:
    c = code.lower().strip()
    aliases = {"parisk": "par", "cov": "covar", "theil": "ti"}
    return aliases.get(c, c)


def who_summary(
    data: Any,
    outcome: str | None = None,
    dimension: str | None = None,
    measures: list[str] | str = "all",
    ordered: bool | None = None,
    favorable: bool | None = None,
    reference_group: Any | None = None,
    scale: float | None = None,
    heat_scaling: bool = True,
    confidence_level: float = 0.95,
    n_sim: int = 2000,
    seed: int = 42,
    weights: str | None = None,
    strata: str | None = None,
    psu: str | None = None,
    fpc: str | None = None,
    lonely_psu: str = "remove",
) -> InequalityResult:
    """Compute any subset (or all 21) of the WHO Health Inequality Monitor summary measures."""
    if isinstance(data, GroupedHealthData):
        eff_ordered = data.ordered if ordered is None else bool(ordered)
        eff_favorable = data.favorable if favorable is None else favorable
        eff_ref = data.reference_group if reference_group is None else reference_group
        eff_scale = data.scale if scale is None else float(scale)
        target_codes = _resolve_requested_measures(measures, eff_ordered, eff_ref is not None)
        _check_polarity_guardrail(target_codes, eff_favorable, eff_ordered)
        return _compute_who_from_grouped(
            gdata=data,
            target_codes=target_codes,
            ordered=eff_ordered,
            favorable=eff_favorable,
            reference_group=eff_ref,
            scale=eff_scale,
            heat_scaling=heat_scaling,
            confidence_level=confidence_level,
            n_sim=n_sim,
            seed=seed,
        )

    if outcome is None or dimension is None:
        raise ValueError("`outcome` and `dimension` are required when `data` is microdata.")

    svy = _coerce_survey_container(
        data, weights=weights, strata=strata, psu=psu, fpc=fpc, lonely_psu=lonely_psu
    )
    eff_ordered = True if ordered is None else bool(ordered)
    eff_scale = 1.0 if scale is None else float(scale)
    target_codes = _resolve_requested_measures(measures, eff_ordered, reference_group is not None)
    _check_polarity_guardrail(target_codes, favorable, eff_ordered)

    return _compute_who_from_survey(
        svy=svy,
        outcome=outcome,
        dimension=dimension,
        target_codes=target_codes,
        ordered=eff_ordered,
        favorable=favorable,
        reference_group=reference_group,
        scale=eff_scale,
        heat_scaling=heat_scaling,
        confidence_level=confidence_level,
        n_sim=n_sim,
        seed=seed,
    )


def _resolve_requested_measures(
    measures: list[str] | str, ordered: bool, has_ref: bool
) -> list[str]:
    if isinstance(measures, str) and measures.lower().strip() == "all":
        base = list(ALL_ORDERED_MEASURES if ordered else ALL_UNORDERED_MEASURES)
        if not has_ref:
            # When no explicit reference_group is set, default `ref` to most advantaged (ordered)
            # or best-performing subgroup so all 21 measures compute cleanly just like WHO `healthequal`!
            return base
        return base

    raw_list = [measures] if isinstance(measures, str) else list(measures)
    codes = [_normalize_measure_code(m) for m in raw_list]
    for c in codes:
        if c not in WHO_MEASURE_NAMES:
            raise ValueError(
                f"Unknown WHO measure code `{c}`. Valid codes: {sorted(WHO_MEASURE_NAMES.keys())}."
            )
        if not ordered and c in {"aci", "rci", "sii", "rii"}:
            raise ValueError(
                f"Measure `{c}` requires an ordered dimension (`ordered=True`)."
            )
    return codes


def _check_polarity_guardrail(
    codes: list[str], favorable: bool | None, ordered: bool
) -> None:
    needs_pol = [c for c in codes if c in POLARITY_REQUIRED_MEASURES]
    if needs_pol and favorable is None:
        raise ValueError(
            f"Explicit `favorable=True` (e.g., immunization coverage) or `favorable=False` "
            f"(e.g., mortality/stunting) is required to compute {needs_pol} without ambiguity."
        )


def _select_comparison_indices(
    y: np.ndarray,
    subgroups: list[Any],
    ordered: bool,
    favorable: bool | None,
    reference_group: Any | None,
) -> tuple[int, int, int, int]:
    """Return `(idx_high_or_best, idx_low_or_worst, idx_best, idx_ref)`."""
    fav = True if favorable is None else bool(favorable)
    idx_best = int(np.argmax(y) if fav else np.argmin(y))
    idx_worst = int(np.argmin(y) if fav else np.argmax(y))

    idx_ref = idx_best
    if reference_group is not None:
        matched = [i for i, g in enumerate(subgroups) if g == reference_group or str(g) == str(reference_group)]
        if not matched:
            raise ValueError(
                f"`reference_group={reference_group!r}` not found in subgroups {subgroups}."
            )
        idx_ref = matched[0]
    elif ordered:
        # In WHO HEAT, for ordered dimensions (0=most disadvantaged ... J-1=most advantaged),
        # the target subgroup for PAR/PAF/MDR is the most advantaged group (J - 1)!
        idx_ref = len(y) - 1

    if ordered:
        if fav:
            # Advantageous vs Disadvantaged (e.g. Q5 - Q1, Q5 / Q1)
            idx_num, idx_den = len(y) - 1, 0
        else:
            # Adverse indicator: WHO HEAT defines D = y_disadvantaged - y_advantaged >= 0 when disadvantaged worse,
            # or if reference_group supplied, compares extreme to reference. Following WHO Handbook:
            # D = y_worst_ordered (Q1) - y_best_ordered (Q5) so excess burden is positive!
            idx_num, idx_den = 0, len(y) - 1
    else:
        if reference_group is not None:
            # Max deviation vs reference, or worst vs reference
            idx_num = idx_worst if not fav else idx_best
            idx_den = idx_ref
            if idx_num == idx_den:
                idx_num = idx_best if not fav else idx_worst
        else:
            # Unordered without reference: highest vs lowest (so D >= 0 and R >= 1 per WHO HEAT!)
            idx_num = int(np.argmax(y))
            idx_den = int(np.argmin(y))

    return idx_num, idx_den, idx_best, idx_ref


def _eval_single_who_subgroup_metric(
    code: str,
    y: np.ndarray,
    p: np.ndarray,
    subgroups: list[Any],
    ordered: bool,
    favorable: bool | None,
    reference_group: Any | None,
    heat_scaling: bool,
) -> float:
    mu = float(np.sum(p * y))
    j_len = len(y)
    idx_num, idx_den, idx_best, idx_ref = _select_comparison_indices(
        y, subgroups, ordered, favorable, reference_group
    )

    if code == "d":
        return float(y[idx_num] - y[idx_den])
    if code == "r":
        return float(y[idx_num] / max(y[idx_den], 1e-15))
    if code == "par":
        # WHO HEAT: target subgroup is most advantaged (ordered) or best-performing (unordered) or explicit ref
        target_y = y[idx_ref] if (ordered or reference_group is not None) else y[idx_best]
        return float(target_y - mu)
    if code == "paf":
        target_y = y[idx_ref] if (ordered or reference_group is not None) else y[idx_best]
        return float(((target_y - mu) / max(mu, 1e-15)) * 100.0)
    if code == "bgv":
        return float(np.sum(p * ((y - mu) ** 2)))
    if code == "bgsd":
        return float(np.sqrt(max(float(np.sum(p * ((y - mu) ** 2))), 0.0)))
    if code == "covar":
        bgsd = float(np.sqrt(max(float(np.sum(p * ((y - mu) ** 2))), 0.0)))
        mult = 100.0 if heat_scaling else 1.0
        return float((bgsd / max(mu, 1e-15)) * mult)
    if code == "mdmw":
        return float(np.sum(p * np.abs(y - mu)))
    if code == "mdmu":
        return float(np.mean(np.abs(y - mu)))
    if code == "mdbw":
        return float(np.sum(p * np.abs(y - y[idx_best])))
    if code == "mdbu":
        return float(np.mean(np.abs(y - y[idx_best])))
    if code == "mdrw":
        return float(np.sum(p * np.abs(y - y[idx_ref])))
    if code == "mdru":
        return float(np.mean(np.abs(y - y[idx_ref])))
    if code == "idisw":
        return float((np.sum(p * np.abs(y - y[idx_best])) / max(mu, 1e-15)) * 100.0)
    if code == "idisu":
        if j_len <= 1:
            return 0.0
        # Keppel (2005) / WHO `idisu`: (sum_{j != best} |y_j - y_best| / (J - 1)) / y_best * 100
        denom = max(abs(float(y[idx_best])), 1e-15)
        total_diff = float(np.sum(np.abs(y - y[idx_best])))  # j==idx_best contributes 0
        return float(((total_diff / (j_len - 1.0)) / denom) * 100.0)
    if code == "ti":
        y_pos = np.maximum(y, 1e-15)
        mu_pos = float(np.sum(p * y_pos))
        ti_raw = float(np.sum(p * (y_pos / mu_pos) * np.log(y_pos / mu_pos)))
        return ti_raw * (1000.0 if heat_scaling else 1.0)
    if code == "mld":
        y_pos = np.maximum(y, 1e-15)
        mu_pos = float(np.sum(p * y_pos))
        mld_raw = float(np.sum(p * np.log(mu_pos / y_pos)))
        return mld_raw * (1000.0 if heat_scaling else 1.0)

    raise ValueError(f"Unhandled subgroup code `{code}`.")


def _compute_who_from_grouped(
    gdata: GroupedHealthData,
    target_codes: list[str],
    ordered: bool,
    favorable: bool | None,
    reference_group: Any | None,
    scale: float,
    heat_scaling: bool,
    confidence_level: float,
    n_sim: int,
    seed: int,
) -> InequalityResult:
    df = gdata.df
    subgroups = df[gdata.subgroup].tolist()
    y_j = to_clean_float_array(df[gdata.estimate], name=gdata.estimate)
    if scale != gdata.scale:
        y_j = y_j * (scale / gdata.scale)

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
    if scale != gdata.scale:
        se_j = se_j * (scale / gdata.scale)

    p_j = pop_j / np.sum(pop_j)
    z_crit = float(stats.norm.ppf(1.0 - 0.5 * (1.0 - confidence_level)))

    small_cells = 0
    if gdata.sample_size and gdata.sample_size in df.columns:
        n_j = to_clean_float_array(df[gdata.sample_size], name=gdata.sample_size)
        small_cells = int(np.sum(n_j < 25))

    # Pre-compute ordered regression/rank measures if requested
    ci_res_std = ci_res_gen = sii_rii_res = None
    if any(c in target_codes for c in ("aci", "rci")):
        ci_res_gen = concentration_index(
            gdata, method="generalized", confidence_level=confidence_level
        )
        ci_res_std = concentration_index(
            gdata, method="standard", confidence_level=confidence_level
        )
    if any(c in target_codes for c in ("sii", "rii")):
        sii_rii_res = sii_rii(
            gdata, confidence_level=confidence_level, n_sim=n_sim, seed=seed
        )

    rows: list[dict[str, Any]] = []
    for code in target_codes:
        m_name = WHO_MEASURE_NAMES[code]
        if code == "aci" and ci_res_gen is not None:
            r0 = ci_res_gen.table.iloc[0]
            rows.append(_row_from_sub(m_name, float(r0["estimate"]), float(r0["se"]), float(r0["ci_low"]), float(r0["ci_high"]), len(df), float(np.sum(pop_j))))
            continue
        if code == "rci" and ci_res_std is not None:
            r0 = ci_res_std.table.iloc[0]
            mult = 100.0 if heat_scaling else 1.0
            rows.append(_row_from_sub(m_name, float(r0["estimate"]) * mult, float(r0["se"]) * mult, float(r0["ci_low"]) * mult, float(r0["ci_high"]) * mult, len(df), float(np.sum(pop_j))))
            continue
        if code == "sii" and sii_rii_res is not None:
            r0 = sii_rii_res.table.iloc[0]
            rows.append(_row_from_sub(m_name, float(r0["estimate"]), float(r0["se"]), float(r0["ci_low"]), float(r0["ci_high"]), len(df), float(np.sum(pop_j))))
            continue
        if code == "rii" and sii_rii_res is not None:
            r1 = sii_rii_res.table.iloc[1]
            rows.append(_row_from_sub(m_name, float(r1["estimate"]), float(r1["se"]), float(r1["ci_low"]), float(r1["ci_high"]), len(df), float(np.sum(pop_j))))
            continue

        pt = _eval_single_who_subgroup_metric(
            code, y_j, p_j, subgroups, ordered, favorable, reference_group, heat_scaling
        )

        # Analytical Delta SEs for smooth pairwise/variance/attributable measures, MC for non-smooth
        idx_num, idx_den, idx_best, idx_ref = _select_comparison_indices(
            y_j, subgroups, ordered, favorable, reference_group
        )
        if code == "d" and ordered:
            se_val = float(np.sqrt(se_j[idx_num] ** 2 + se_j[idx_den] ** 2))
            ci_l, ci_h = pt - z_crit * se_val, pt + z_crit * se_val
        elif code == "r" and ordered and y_j[idx_num] > 0 and y_j[idx_den] > 0:
            se_log = float(np.sqrt((se_j[idx_num] / y_j[idx_num]) ** 2 + (se_j[idx_den] / y_j[idx_den]) ** 2))
            se_val = pt * se_log
            ci_l = float(np.exp(np.log(pt) - z_crit * se_log))
            ci_h = float(np.exp(np.log(pt) + z_crit * se_log))
        elif code == "par" and (ordered or reference_group is not None):
            grad = -p_j.copy()
            grad[idx_ref] += 1.0
            se_val = float(np.sqrt(np.sum((grad * se_j) ** 2)))
            ci_l, ci_h = pt - z_crit * se_val, pt + z_crit * se_val
        elif code == "paf" and (ordered or reference_group is not None):
            mu = float(np.sum(p_j * y_j))
            y_t = float(y_j[idx_ref])
            # PAF = 100 * (y_t / mu - 1) => d(PAF)/dy_k = 100 * (I(k=ref)*mu - y_t*p_k) / mu^2
            grad = -100.0 * y_t * p_j / (mu * mu)
            grad[idx_ref] += 100.0 / mu
            se_val = float(np.sqrt(np.sum((grad * se_j) ** 2)))
            ci_l, ci_h = pt - z_crit * se_val, pt + z_crit * se_val
        elif code == "bgv":
            mu = float(np.sum(p_j * y_j))
            grad = 2.0 * p_j * (y_j - mu)
            se_val = float(np.sqrt(np.sum((grad * se_j) ** 2)))
            ci_l, ci_h = max(0.0, pt - z_crit * se_val), pt + z_crit * se_val
        else:
            upper_b = scale if np.all((y_j >= 0.0) & (y_j <= scale)) and scale in (1.0, 100.0) else None
            se_val, ci_l, ci_h = grouped_monte_carlo_ci(
                metric_fn=lambda y_draw, _c=code: _eval_single_who_subgroup_metric(
                    _c, y_draw, p_j, subgroups, ordered, favorable, reference_group, heat_scaling
                ),
                estimates=y_j,
                standard_errors=se_j,
                bounds=(1e-8, upper_b),
                n_sim=n_sim,
                confidence_level=confidence_level,
                seed=seed,
            )

        rows.append(_row_from_sub(m_name, pt, se_val, ci_l, ci_h, len(df), float(np.sum(pop_j))))

    out_df = pd.DataFrame(rows)
    return InequalityResult(
        table=out_df,
        title=f"Summary inequality measures by {gdata.subgroup}",
        metadata={
            "outcome": gdata.estimate,
            "dimension": gdata.subgroup,
            "measures": out_df["measure"].tolist(),
            "favorable": favorable,
            "data_mode": "grouped",
            "vce_method": "delta_mc",
            "small_cells_under_25": small_cells,
            "confidence_level": confidence_level,
        },
    )


def _compute_who_from_survey(
    svy: SurveyHealthData,
    outcome: str,
    dimension: str,
    target_codes: list[str],
    ordered: bool,
    favorable: bool | None,
    reference_group: Any | None,
    scale: float,
    heat_scaling: bool,
    confidence_level: float,
    n_sim: int,
    seed: int,
) -> InequalityResult:
    df = svy.df
    for col in (outcome, dimension):
        if col not in df.columns:
            raise KeyError(f"`{col}` not found in dataset.")

    valid = df[[outcome, dimension]].notna().all(axis=1).to_numpy()
    y_full = np.where(valid, pd.to_numeric(df[outcome], errors="coerce").fillna(0.0).to_numpy(), 0.0)
    w_full, st_full, psu_full, fpc_full = svy.get_design_arrays()
    w_valid_sum = float(np.sum(w_full[valid]))

    dim_series = df.loc[valid, dimension]
    if isinstance(dim_series.dtype, pd.CategoricalDtype):
        subgroups = [c for c in dim_series.cat.categories if (dim_series == c).any()]
    else:
        subgroups = sorted(dim_series.unique().tolist(), key=lambda x: (float(x) if isinstance(x, (int, float, np.number)) else str(x)))

    j_len = len(subgroups)
    if j_len < 2:
        raise ValueError(f"Dimension `{dimension}` has fewer than 2 observed subgroups ({subgroups}).")

    # Compute design-based subgroup means, SEs, and unweighted cell counts
    psi_means = np.zeros((len(df), j_len), dtype=np.float64)
    y_j = np.zeros(j_len, dtype=np.float64)
    pop_j = np.zeros(j_len, dtype=np.float64)
    n_j = np.zeros(j_len, dtype=np.int64)

    for j, sg in enumerate(subgroups):
        m_j = valid & (df[dimension].to_numpy() == sg)
        n_j[j] = int(np.sum(m_j))
        w_j = float(np.sum(w_full[m_j]))
        pop_j[j] = w_j
        mu_j = float(np.sum(w_full[m_j] * y_full[m_j]) / w_j) * scale
        y_j[j] = mu_j
        psi_means[m_j, j] = (w_valid_sum / w_j) * (y_full[m_j] * scale - mu_j)

    vsum_means = ultimate_cluster_variance(
        psi=psi_means,
        weights=w_full,
        strata=st_full,
        psu=psu_full,
        fpc=fpc_full,
        domain_mask=valid,
        lonely_psu=svy.lonely_psu,
    )
    se_j = vsum_means.se
    small_cells = int(np.sum(n_j < 25))

    # Build temporary GroupedHealthData for subgroup-level non-ordered & simple metrics
    g_df = pd.DataFrame(
        {
            dimension: subgroups,
            "__est__": y_j,
            "__se__": se_j,
            "__pop__": pop_j,
            "__n__": n_j,
        }
    )
    gdata = GroupedHealthData(
        g_df,
        subgroup=dimension,
        estimate="__est__",
        se="__se__",
        population="__pop__",
        ordered=ordered,
        favorable=favorable,
        reference_group=reference_group,
        scale=scale,
        sample_size="__n__",
    )

    # For ordered complex metrics (`aci`, `rci`, `sii`, `rii`), use unit-record complex survey microdata directly!
    sub_codes = [c for c in target_codes if c not in {"aci", "rci", "sii", "rii"}]
    grouped_map: dict[str, dict[str, Any]] = {}
    if sub_codes:
        g_res = _compute_who_from_grouped(
            gdata=gdata,
            target_codes=sub_codes,
            ordered=ordered,
            favorable=favorable,
            reference_group=reference_group,
            scale=scale,
            heat_scaling=heat_scaling,
            confidence_level=confidence_level,
            n_sim=n_sim,
            seed=seed,
        )
        for c_code, r_dict in zip(sub_codes, g_res.table.to_dict(orient="records")):
            r_dict["n_obs"] = int(np.sum(valid))
            r_dict["sum_weights"] = w_valid_sum
            grouped_map[c_code] = r_dict

    # Encode ordered dimension to numeric rank codes 0..J-1 for microdata SII/RII/ACI/RCI
    micro_map: dict[str, dict[str, Any]] = {}
    if any(c in target_codes for c in ("aci", "rci", "sii", "rii")):
        rank_map = {sg: float(idx) for idx, sg in enumerate(subgroups)}
        df_tmp = df.copy()
        df_tmp["__who_rank_code__"] = df_tmp[dimension].map(rank_map)
        df_tmp["__who_scaled_y__"] = pd.to_numeric(df_tmp[outcome], errors="coerce") * scale
        svy_tmp = SurveyHealthData(
            df_tmp,
            weights=svy.weights,
            strata=svy.strata,
            psu=svy.psu,
            fpc=svy.fpc,
            rep_weights=svy.rep_weights,
            rep_type=svy.rep_type,
            fay_rho=svy.fay_rho,
            lonely_psu=svy.lonely_psu,
        )

        if "aci" in target_codes:
            res_aci = concentration_index(
                svy_tmp,
                outcome="__who_scaled_y__",
                rank="__who_rank_code__",
                method="generalized",
                confidence_level=confidence_level,
            )
            r0 = res_aci.table.iloc[0].to_dict()
            r0["measure"] = WHO_MEASURE_NAMES["aci"]
            micro_map["aci"] = r0

        if "rci" in target_codes:
            res_rci = concentration_index(
                svy_tmp,
                outcome="__who_scaled_y__",
                rank="__who_rank_code__",
                method="standard",
                confidence_level=confidence_level,
            )
            r0 = res_rci.table.iloc[0].to_dict()
            mult = 100.0 if heat_scaling else 1.0
            r0["measure"] = WHO_MEASURE_NAMES["rci"]
            r0["estimate"] *= mult
            r0["se"] *= mult
            r0["ci_low"] *= mult
            r0["ci_high"] *= mult
            micro_map["rci"] = r0

        if any(c in target_codes for c in ("sii", "rii")):
            # Pass unscaled [0,1] outcome with `scale=scale` so logit_marginal works when scale=100!
            res_sr = sii_rii(
                svy_tmp,
                outcome=outcome,
                rank="__who_rank_code__",
                scale=scale,
                confidence_level=confidence_level,
            )
            if "sii" in target_codes:
                rs0 = res_sr.table.iloc[0].to_dict()
                rs0["measure"] = WHO_MEASURE_NAMES["sii"]
                micro_map["sii"] = rs0
            if "rii" in target_codes:
                rs1 = res_sr.table.iloc[1].to_dict()
                rs1["measure"] = WHO_MEASURE_NAMES["rii"]
                micro_map["rii"] = rs1

    ordered_rows: list[dict[str, Any]] = []
    cols_keep = ["measure", "estimate", "se", "ci_low", "ci_high", "n_obs", "sum_weights"]
    for code in target_codes:
        src = micro_map.get(code) or grouped_map[code]
        ordered_rows.append({k: src.get(k) for k in cols_keep})

    out_df = pd.DataFrame(ordered_rows)
    return InequalityResult(
        table=out_df,
        title=f"Summary inequality measures of {outcome} by {dimension}",
        metadata={
            "outcome": outcome,
            "dimension": dimension,
            "measures": out_df["measure"].tolist(),
            "favorable": favorable,
            "data_mode": "survey",
            "vce_method": "if",
            "n_obs": int(np.sum(valid)),
            "sum_weights": w_valid_sum,
            "n_strata": vsum_means.n_strata,
            "n_psu": vsum_means.n_psu,
            "df": vsum_means.df,
            "mean_deff": float(np.nanmean(vsum_means.deff)) if vsum_means.deff is not None else None,
            "small_cells_under_25": small_cells,
            "confidence_level": confidence_level,
        },
    )


def _row_from_sub(
    measure: str,
    est: float,
    se: float,
    ci_l: float,
    ci_h: float,
    n_obs: int,
    sum_w: float,
) -> dict[str, Any]:
    return {
        "measure": measure,
        "estimate": est,
        "se": se,
        "ci_low": ci_l,
        "ci_high": ci_h,
        "n_obs": n_obs,
        "sum_weights": sum_w,
    }
