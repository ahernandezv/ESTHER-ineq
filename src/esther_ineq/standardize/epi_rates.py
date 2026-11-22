"""Epidemiological Direct & Indirect Rate Standardization (`DSR`, `ISR`, `SMR`).

Implements exact Poisson-Gamma confidence intervals (Dobson et al., 1991; Fay & Feuer, 1997;
Byar's approximation; matching UKHSA `PHEindicatormethods::calculate_dsr` and `calculate_ISRatio`)
along with built-in WHO World (2000-2025), Segi (1960), and PAHO/European standard populations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from esther_ineq._dataframe import ensure_pandas_df, to_clean_float_array
from esther_ineq.core.results import InequalityResult

STANDARD_POPULATIONS: dict[str, dict[str, float]] = {
    # Ahmad et al. (2001) WHO World Standard Population 2000-2025 (sums to 100,000)
    "who_2000_2025": {
        "0-4": 8860.0,
        "5-9": 8690.0,
        "10-14": 8600.0,
        "15-19": 8470.0,
        "20-24": 8220.0,
        "25-29": 7930.0,
        "30-34": 7610.0,
        "35-39": 7150.0,
        "40-44": 6590.0,
        "45-49": 6040.0,
        "50-54": 5370.0,
        "55-59": 4550.0,
        "60-64": 3720.0,
        "65-69": 2960.0,
        "70-74": 2210.0,
        "75-79": 1520.0,
        "80-84": 910.0,
        "85+": 630.0,
    },
    # Classical Segi (1960) / Doll World Standard Population (sums to 100,000)
    "segi_1960": {
        "0-4": 12000.0,
        "5-9": 10000.0,
        "10-14": 9000.0,
        "15-19": 9000.0,
        "20-24": 8000.0,
        "25-29": 8000.0,
        "30-34": 6000.0,
        "35-39": 6000.0,
        "40-44": 6000.0,
        "45-49": 6000.0,
        "50-54": 5000.0,
        "55-59": 4000.0,
        "60-64": 4000.0,
        "65-69": 3000.0,
        "70-74": 2000.0,
        "75-79": 1000.0,
        "80-84": 500.0,
        "85+": 500.0,
    },
    # Eurostat / PAHO 18-band Standard Population 2013 (85+ pooled, sums to 100,000)
    "european_2013": {
        "0-4": 5000.0,
        "5-9": 5500.0,
        "10-14": 5500.0,
        "15-19": 5500.0,
        "20-24": 6000.0,
        "25-29": 6000.0,
        "30-34": 6500.0,
        "35-39": 7000.0,
        "40-44": 7000.0,
        "45-49": 7000.0,
        "50-54": 7000.0,
        "55-59": 6500.0,
        "60-64": 6000.0,
        "65-69": 5500.0,
        "70-74": 5000.0,
        "75-79": 4000.0,
        "80-84": 2500.0,
        "85+": 2500.0,
    },
    # Compact 5-band broad life-course WHO standard (useful for district surveillance tables)
    "who_broad_5": {
        "0-14": 26150.0,
        "15-29": 24620.0,
        "30-44": 21350.0,
        "45-59": 15960.0,
        "60+": 11950.0,
    },
}


def get_standard_population(name: str = "who_2000_2025") -> pd.DataFrame:
    """Return a built-in age standard population table (`age_group`, `std_pop`, `std_weight`)."""
    key = name.lower().strip()
    aliases = {"who": "who_2000_2025", "segi": "segi_1960", "esp2013": "european_2013", "paho": "who_2000_2025"}
    key = aliases.get(key, key)
    if key not in STANDARD_POPULATIONS:
        raise ValueError(
            f"Unknown standard population `{name}`. Available: {sorted(STANDARD_POPULATIONS.keys())}."
        )
    mapping = STANDARD_POPULATIONS[key]
    df = pd.DataFrame(
        {"age_group": list(mapping.keys()), "std_pop": list(mapping.values())}
    )
    df["std_weight"] = df["std_pop"] / df["std_pop"].sum()
    return df


def _exact_poisson_limits(count: float, alpha: float) -> tuple[float, float]:
    """Exact Garwood (1936) central chi-square Poisson limits for observed event count `O`."""
    if count <= 0.0:
        low = 0.0
    else:
        low = 0.5 * float(stats.chi2.ppf(0.5 * alpha, df=2.0 * count))
    high = 0.5 * float(stats.chi2.ppf(1.0 - 0.5 * alpha, df=2.0 * (count + 1.0)))
    return low, high


def _byar_poisson_limits(count: float, alpha: float) -> tuple[float, float]:
    """Byar's accurate cube-root approximation for Poisson count limits (`count >= 10`)."""
    if count <= 0.0:
        return _exact_poisson_limits(count, alpha)
    z = float(stats.norm.ppf(1.0 - 0.5 * alpha))
    low = count * ((1.0 - 1.0 / (9.0 * count) - z / (3.0 * np.sqrt(count))) ** 3)
    c_p = count + 1.0
    high = c_p * ((1.0 - 1.0 / (9.0 * c_p) + z / (3.0 * np.sqrt(c_p))) ** 3)
    return max(0.0, float(low)), float(high)


def direct_standardize(
    data: Any,
    events: str,
    population: str,
    stratum: str,
    group: str | None = None,
    standard_pop: str | dict[Any, float] | pd.DataFrame = "who_2000_2025",
    std_pop_col: str | None = None,
    multiplier: float = 100_000.0,
    ci_method: str = "dobson",
    confidence_level: float = 0.95,
) -> InequalityResult:
    """Compute Directly Standardized Rates (`DSR`) with exact Dobson / Fay-Feuer Poisson-Gamma CIs.

    Matches UKHSA `PHEindicatormethods::calculate_dsr`.
    """
    df_in, _ = ensure_pandas_df(data)
    df = df_in.copy()
    for col in (events, population, stratum):
        if col not in df.columns:
            raise KeyError(f"`{col}` not found in data columns: {list(df.columns)}.")
    if group is not None and group not in df.columns:
        raise KeyError(f"`group={group!r}` not found in data.")

    if std_pop_col is not None:
        if std_pop_col not in df.columns:
            raise KeyError(f"`std_pop_col={std_pop_col!r}` not found in data.")
        std_map = df.groupby(stratum, observed=True)[std_pop_col].first().to_dict()
    elif isinstance(standard_pop, str):
        sp_df = get_standard_population(standard_pop)
        std_map = dict(zip(sp_df["age_group"], sp_df["std_pop"]))
    elif isinstance(standard_pop, dict):
        std_map = {k: float(v) for k, v in standard_pop.items()}
    elif isinstance(standard_pop, pd.DataFrame):
        if len(standard_pop.columns) < 2:
            raise ValueError("`standard_pop` DataFrame must have at least 2 columns (stratum, weight).")
        c0, c1 = standard_pop.columns[0], standard_pop.columns[1]
        std_map = dict(zip(standard_pop[c0], standard_pop[c1].astype(float)))
    else:
        raise TypeError("Unsupported `standard_pop` specification.")

    alpha = 1.0 - confidence_level
    ci_m = ci_method.lower().strip()
    groups_iter: list[tuple[str, pd.DataFrame]]
    if group is None:
        groups_iter = [("Overall", df)]
    else:
        groups_iter = [(str(g), sub) for g, sub in df.groupby(group, sort=False, observed=True)]

    rows: list[dict[str, Any]] = []
    for grp_name, sub_df in groups_iter:
        strata_vals = sub_df[stratum].astype(str).tolist()
        missing_st = [s for s in strata_vals if s not in {str(k) for k in std_map}]
        if missing_st:
            raise KeyError(
                f"Strata {missing_st} in group `{grp_name}` missing from `standard_pop` keys {list(std_map.keys())}."
            )
        str_std_map = {str(k): float(v) for k, v in std_map.items()}
        raw_w = np.array([str_std_map[s] for s in strata_vals], dtype=np.float64)
        pi_a = raw_w / np.sum(raw_w)

        d_a = to_clean_float_array(sub_df[events], name=events)
        n_a = to_clean_float_array(sub_df[population], name=population)
        if np.any(n_a <= 0):
            raise ValueError(f"Zero or negative population denominator in group `{grp_name}`.")

        total_d = float(np.sum(d_a))
        total_n = float(np.sum(n_a))
        crude_rate = (total_d / total_n) * multiplier
        dsr = float(np.sum(pi_a * (d_a / n_a))) * multiplier
        var_unscaled = float(np.sum(((pi_a / n_a) ** 2) * d_a))
        se_dsr = multiplier * float(np.sqrt(max(var_unscaled, 0.0)))

        o_low, o_high = (
            _byar_poisson_limits(total_d, alpha)
            if ci_m == "byar"
            else _exact_poisson_limits(total_d, alpha)
        )
        if total_d == 0.0:
            ci_low = 0.0
            ci_high = multiplier * float(np.max(pi_a / n_a)) * o_high
        elif ci_m in {"dobson", "byar"}:
            scale_d = float(np.sqrt((multiplier * multiplier * var_unscaled) / total_d))
            ci_low = max(0.0, dsr + scale_d * (o_low - total_d))
            ci_high = dsr + scale_d * (o_high - total_d)
        elif ci_m == "normal":
            z = float(stats.norm.ppf(1.0 - 0.5 * alpha))
            ci_low = max(0.0, dsr - z * se_dsr)
            ci_high = dsr + z * se_dsr
        else:
            raise ValueError("`ci_method` must be `'dobson'`, `'byar'`, or `'normal'`.")

        row_entry: dict[str, Any] = {
            "measure": f"Directly standardized rate per {multiplier:,.0f}",
            "domain": grp_name,
            "events": total_d,
            "population": total_n,
            "crude_rate": crude_rate,
            "estimate": dsr,
            "se": se_dsr,
            "ci_low": ci_low,
            "ci_high": ci_high,
        }
        rows.append(row_entry)

    out_df = pd.DataFrame(rows)
    return InequalityResult(
        table=out_df,
        title=f"Directly standardized rates of {events} by {group or 'total'}",
        metadata={
            "outcome": events,
            "dimension": group or "Overall",
            "measures": ["Directly standardized rate"],
            "data_mode": "grouped",
            "vce_method": f"poisson_gamma:{ci_m}",
            "confidence_level": confidence_level,
        },
    )


def indirect_standardize(
    data: Any,
    events: str,
    population: str,
    stratum: str,
    group: str,
    ref_rates: dict[Any, float] | pd.DataFrame | None = None,
    multiplier: float = 100_000.0,
    output_type: str = "both",
    ci_method: str = "exact",
    confidence_level: float = 0.95,
) -> InequalityResult:
    """Compute Indirectly Standardized Mortality/Morbidity Ratios (`SMR`) and Rates (`ISR`).

    If `ref_rates` is omitted, uses the pooled age-specific rates across all groups in `data`
    as the internal reference schedule.
    """
    df_in, _ = ensure_pandas_df(data)
    df = df_in.copy()
    for col in (events, population, stratum, group):
        if col not in df.columns:
            raise KeyError(f"`{col}` not found in data.")

    if ref_rates is None:
        pooled = df.groupby(stratum, observed=True)[[events, population]].sum()
        rate_map = (pooled[events] / pooled[population]).astype(float).to_dict()
        ref_crude = float(df[events].sum() / df[population].sum())
    elif isinstance(ref_rates, dict):
        rate_map = {k: float(v) for k, v in ref_rates.items()}
        ref_crude = float(np.mean(list(rate_map.values())))
    elif isinstance(ref_rates, pd.DataFrame):
        c0, c1 = ref_rates.columns[0], ref_rates.columns[1]
        rate_map = dict(zip(ref_rates[c0], ref_rates[c1].astype(float)))
        ref_crude = float(ref_rates[c1].mean())
    else:
        raise TypeError("Unsupported `ref_rates` format.")

    str_rate_map = {str(k): float(v) for k, v in rate_map.items()}
    alpha = 1.0 - confidence_level
    ci_m = ci_method.lower().strip()
    otype = output_type.lower().strip()

    rows: list[dict[str, Any]] = []
    for grp_name, sub_df in df.groupby(group, sort=False, observed=True):
        st_keys = sub_df[stratum].astype(str).tolist()
        r_ref = np.array([str_rate_map[s] for s in st_keys], dtype=np.float64)
        d_a = to_clean_float_array(sub_df[events], name=events)
        n_a = to_clean_float_array(sub_df[population], name=population)

        obs = float(np.sum(d_a))
        exp = float(np.sum(n_a * r_ref))
        if exp <= 0.0:
            raise ValueError(f"Expected events `E == 0` in group `{grp_name}`.")

        smr = obs / exp
        se_smr = float(np.sqrt(max(obs, 0.0)) / exp)
        o_low, o_high = (
            _byar_poisson_limits(obs, alpha) if ci_m == "byar" else _exact_poisson_limits(obs, alpha)
        )
        smr_low, smr_high = o_low / exp, o_high / exp

        if otype in {"smr", "both"}:
            rows.append(
                {
                    "measure": "Indirectly standardized ratio",
                    "domain": str(grp_name),
                    "observed": obs,
                    "expected": exp,
                    "estimate": smr,
                    "se": se_smr,
                    "ci_low": smr_low,
                    "ci_high": smr_high,
                }
            )
        if otype in {"isr", "both"}:
            scale_isr = ref_crude * multiplier
            rows.append(
                {
                    "measure": f"Indirectly standardized rate per {multiplier:,.0f}",
                    "domain": str(grp_name),
                    "observed": obs,
                    "expected": exp,
                    "estimate": smr * scale_isr,
                    "se": se_smr * scale_isr,
                    "ci_low": smr_low * scale_isr,
                    "ci_high": smr_high * scale_isr,
                }
            )

    out_df = pd.DataFrame(rows)
    return InequalityResult(
        table=out_df,
        title=f"Indirectly standardized ratios and rates of {events} by {group}",
        metadata={
            "outcome": events,
            "dimension": group,
            "measures": out_df["measure"].unique().tolist(),
            "data_mode": "grouped",
            "vce_method": f"poisson_exact:{ci_m}",
            "confidence_level": confidence_level,
        },
    )
