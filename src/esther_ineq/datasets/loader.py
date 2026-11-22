"""Built-in epidemiological & complex-survey benchmark datasets for `ESTHER-ineq`."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import special

from esther_ineq._dataframe import convert_output_df
from esther_ineq.standardize.epi_rates import STANDARD_POPULATIONS, get_standard_population


def load_survey_mch(n: int = 1200, seed: int = 2026, output: str = "pandas") -> Any:
    """Load a realistic stratified two-stage cluster Maternal & Child Health survey (DHS/ENDES style).

    Includes strata (`stratum_id`), PSUs (`cluster_id`), probability weights (`sample_weight`),
    two waves (`survey_wave` in `{2018, 2025}`), continuous & quintile wealth (`wealth_score`,
    `wealth_quintile`), maternal education (`mother_edu`), geographic strata (`region`, `area`),
    biological/clinical need (`child_age_mo`, `female`, `chronic_morbidity`), adverse & favorable
    binary outcomes (`stunting`, `full_immunization`), healthcare utilization (`outpatient_visits`),
    and positive `household_income`.
    """
    rng = np.random.default_rng(seed)
    regions = ["Coast", "Highlands", "Jungle"]
    areas = ["Urban", "Rural"]
    strata_defs = [(r, a) for r in regions for a in areas]  # 6 strata
    n_strata = len(strata_defs)
    psus_per_stratum = 10
    total_psus = n_strata * psus_per_stratum  # 60 PSUs

    base_per_psu = max(n // total_psus, 4)
    rows: list[dict[str, Any]] = []
    obs_id = 0

    for s_idx, (reg, ar) in enumerate(strata_defs):
        stratum_code = f"S{s_idx + 1}_{reg[:3]}_{ar[:3]}"
        base_wealth_shift = (0.75 if reg == "Coast" else (-0.45 if reg == "Highlands" else -0.60)) + (
            0.65 if ar == "Urban" else -0.65
        )
        base_wgt = (1.35 if reg == "Coast" else (0.95 if reg == "Highlands" else 0.70)) * (
            1.15 if ar == "Urban" else 0.85
        )

        for p_local in range(psus_per_stratum):
            psu_id = s_idx * psus_per_stratum + p_local + 1
            psu_re_wealth = float(rng.normal(0.0, 0.35))
            psu_re_health = float(rng.normal(0.0, 0.28))
            m_obs = base_per_psu + (1 if obs_id + (total_psus - psu_id + 1) * base_per_psu < n else 0)

            for _ in range(m_obs):
                obs_id += 1
                wave = int(rng.choice([2018, 2025]))
                wave_shift = 0.20 if wave == 2025 else 0.0

                w_obs = float(base_wgt * rng.lognormal(mean=0.0, sigma=0.22) * 100.0)
                wealth = float(base_wealth_shift + wave_shift + psu_re_wealth + rng.normal(0.0, 0.85))
                income = float(np.exp(6.2 + 0.58 * wealth + rng.normal(0.0, 0.25)))

                edu_latent = wealth + rng.normal(0.0, 0.75)
                if edu_latent < -0.45:
                    edu = "None/Primary"
                    edu_num = 0.0
                elif edu_latent < 0.75:
                    edu = "Secondary"
                    edu_num = 1.0
                else:
                    edu = "Higher"
                    edu_num = 2.0

                sanitation = int(rng.random() < float(special.expit(0.2 + 0.95 * wealth + (0.6 if ar == "Urban" else -0.4))))
                age_mo = int(rng.integers(6, 60))
                female = int(rng.integers(0, 2))
                # Poorer children have slightly higher baseline morbidity (tests Gravelle need standardization!)
                morbidity = int(rng.random() < float(special.expit(-1.1 - 0.30 * wealth + 0.012 * (36 - abs(age_mo - 24)))))

                # Adverse outcome: Stunting (concentrated among poorer, less educated, rural)
                eta_stunt = (
                    -1.25
                    - 0.62 * wealth
                    - 0.35 * edu_num
                    - 0.40 * sanitation
                    - (0.25 if wave == 2025 else 0.0)
                    + 0.008 * age_mo
                    + psu_re_health
                )
                stunting = int(rng.random() < float(special.expit(eta_stunt)))

                # Favorable outcome: Full Immunization (concentrated among richer, higher educated, urban)
                eta_imm = (
                    0.55
                    + 0.58 * wealth
                    + 0.38 * edu_num
                    + (0.30 if ar == "Urban" else -0.20)
                    + (0.35 if wave == 2025 else 0.0)
                    - 0.5 * psu_re_health
                )
                full_imm = int(rng.random() < float(special.expit(eta_imm)))

                # Healthcare utilization: driven strongly by clinical need + pro-rich inequity
                mu_visits = float(
                    np.exp(
                        0.15
                        + 0.85 * morbidity
                        - 0.006 * age_mo
                        + 0.12 * female
                        + 0.28 * wealth
                        + 0.18 * edu_num
                    )
                )
                visits = int(rng.poisson(mu_visits))

                rows.append(
                    {
                        "hh_id": obs_id,
                        "survey_wave": wave,
                        "stratum_id": stratum_code,
                        "cluster_id": f"PSU_{psu_id:03d}",
                        "sample_weight": round(w_obs, 3),
                        "region": reg,
                        "area": ar,
                        "wealth_score": round(wealth, 5),
                        "household_income": round(income, 2),
                        "mother_edu": edu,
                        "improved_sanitation": sanitation,
                        "child_age_mo": age_mo,
                        "female": female,
                        "chronic_morbidity": morbidity,
                        "stunting": stunting,
                        "full_immunization": full_imm,
                        "outpatient_visits": visits,
                    }
                )

    df = pd.DataFrame(rows)
    # Assign weighted wealth quintiles 1..5
    df_sorted = df.sort_values("wealth_score", kind="mergesort")
    cum_w = df_sorted["sample_weight"].cumsum() / df_sorted["sample_weight"].sum()
    q_vals = np.ceil(cum_w * 5.0).clip(1, 5).astype(int)
    df.loc[df_sorted.index, "wealth_quintile"] = q_vals
    df["wealth_quintile"] = df["wealth_quintile"].astype(int)
    return convert_output_df(df, backend=output)


def load_who_disaggregated(dimension: str = "both", output: str = "pandas") -> Any:
    """Load a WHO HEAT-style disaggregated surveillance dataset (wealth quintiles & regions).

    Parameters
    ----------
    dimension : {"wealth", "region", "both"}, default "both"
        Filter to ordered wealth quintiles, unordered subnational regions, or both.
    """
    wealth_rows = [
        # DTP3 Immunization Coverage (%, favorable=True) & Under-5 Mortality Rate (per 1,000, favorable=False)
        {"indicator": "dtp3_coverage", "dimension": "wealth_quintile", "ordered": True, "favorable": True, "scale": 100.0, "subgroup": "Q1", "subgroup_order": 1, "estimate": 68.4, "se": 2.1, "population": 225000.0, "sample_size": 1420},
        {"indicator": "dtp3_coverage", "dimension": "wealth_quintile", "ordered": True, "favorable": True, "scale": 100.0, "subgroup": "Q2", "subgroup_order": 2, "estimate": 76.2, "se": 1.8, "population": 210000.0, "sample_size": 1380},
        {"indicator": "dtp3_coverage", "dimension": "wealth_quintile", "ordered": True, "favorable": True, "scale": 100.0, "subgroup": "Q3", "subgroup_order": 3, "estimate": 83.5, "se": 1.6, "population": 198000.0, "sample_size": 1310},
        {"indicator": "dtp3_coverage", "dimension": "wealth_quintile", "ordered": True, "favorable": True, "scale": 100.0, "subgroup": "Q4", "subgroup_order": 4, "estimate": 89.1, "se": 1.4, "population": 187000.0, "sample_size": 1240},
        {"indicator": "dtp3_coverage", "dimension": "wealth_quintile", "ordered": True, "favorable": True, "scale": 100.0, "subgroup": "Q5", "subgroup_order": 5, "estimate": 94.6, "se": 1.1, "population": 180000.0, "sample_size": 1150},
    ]
    region_rows = [
        {"indicator": "dtp3_coverage", "dimension": "region", "ordered": False, "favorable": True, "scale": 100.0, "subgroup": "Metropolitan", "subgroup_order": 1, "estimate": 93.2, "se": 1.2, "population": 340000.0, "sample_size": 1900},
        {"indicator": "dtp3_coverage", "dimension": "region", "ordered": False, "favorable": True, "scale": 100.0, "subgroup": "North Coast", "subgroup_order": 2, "estimate": 86.5, "se": 1.7, "population": 195000.0, "sample_size": 1120},
        {"indicator": "dtp3_coverage", "dimension": "region", "ordered": False, "favorable": True, "scale": 100.0, "subgroup": "Central Valley", "subgroup_order": 3, "estimate": 82.0, "se": 1.9, "population": 160000.0, "sample_size": 950},
        {"indicator": "dtp3_coverage", "dimension": "region", "ordered": False, "favorable": True, "scale": 100.0, "subgroup": "South Highlands", "subgroup_order": 4, "estimate": 74.8, "se": 2.3, "population": 175000.0, "sample_size": 1040},
        {"indicator": "dtp3_coverage", "dimension": "region", "ordered": False, "favorable": True, "scale": 100.0, "subgroup": "Amazon Basin", "subgroup_order": 5, "estimate": 65.1, "se": 2.8, "population": 130000.0, "sample_size": 790},
    ]

    dim_norm = dimension.lower().strip()
    if dim_norm == "wealth":
        df = pd.DataFrame(wealth_rows)
    elif dim_norm == "region":
        df = pd.DataFrame(region_rows)
    elif dim_norm == "both":
        df = pd.DataFrame(wealth_rows + region_rows)
    else:
        raise ValueError("`dimension` must be `'wealth'`, `'region'`, or `'both'`.")
    return convert_output_df(df, backend=output)


def load_district_mortality(seed: int = 2026, output: str = "pandas") -> Any:
    """Load an age-stratified small-area mortality dataset across 24 districts (5 WHO broad age bands).

    Ready for `direct_standardize(..., standard_pop='who_broad_5')`,
    `indirect_standardize(...)`, and `funnel_plot(...)`.
    """
    rng = np.random.default_rng(seed)
    age_bands = ["0-14", "15-29", "30-44", "45-59", "60+"]
    base_rates = np.array([0.00045, 0.00075, 0.00160, 0.00480, 0.02450])
    young_struct = np.array([0.33, 0.27, 0.19, 0.13, 0.08])
    old_struct = np.array([0.17, 0.20, 0.22, 0.21, 0.20])

    rows: list[dict[str, Any]] = []
    for d_idx in range(1, 25):
        quintile = ((d_idx - 1) % 5) + 1  # 1 = Most deprived .. 5 = Least deprived
        tot_pop = int(rng.integers(28_000, 240_000))
        # Richer districts have older age structure (confounding crude rates!) but lower age-specific mortality
        mix = (quintile - 1) / 4.0
        age_shares = (1.0 - mix) * young_struct + mix * old_struct
        age_shares = age_shares / np.sum(age_shares)

        # Inject 2 genuine outlier districts for funnel plot demonstration
        outlier_mult = 1.48 if d_idx == 2 else (0.66 if d_idx == 24 else float(rng.lognormal(0.0, 0.06)))
        rr_deprivation = (1.36 - 0.14 * (quintile - 1)) * outlier_mult

        for a_band, share_a, r_base in zip(age_bands, age_shares, base_rates):
            pop_a = max(int(round(tot_pop * share_a)), 200)
            deaths_a = int(rng.poisson(pop_a * r_base * rr_deprivation))
            rows.append(
                {
                    "district": f"District_{d_idx:02d}",
                    "deprivation_quintile": quintile,
                    "age_group": a_band,
                    "deaths": deaths_a,
                    "population": pop_a,
                }
            )

    return convert_output_df(pd.DataFrame(rows), backend=output)


__all__ = [
    "STANDARD_POPULATIONS",
    "get_standard_population",
    "load_survey_mch",
    "load_who_disaggregated",
    "load_district_mortality",
]
