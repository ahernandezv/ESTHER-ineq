"""Golden tests for Direct/Indirect Epidemiological Standardization (`DSR`, `SMR`, `ISR`) and Horizontal Inequity (`HI`)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from scipy import stats

import esther_ineq as ei


class TestStandardizationAndHI(unittest.TestCase):
    def test_dsr_dobson_exact_golden_benchmark(self) -> None:
        df = pd.DataFrame(
            {
                "area": ["Area_A", "Area_A", "Area_A"],
                "age": ["0-14", "15-59", "60+"],
                "deaths": [10, 30, 60],
                "pop": [10_000, 20_000, 5_000],
            }
        )
        std_pop = {"0-14": 0.30, "15-59": 0.50, "60+": 0.20}
        res = ei.direct_standardize(
            df,
            events="deaths",
            population="pop",
            stratum="age",
            group="area",
            standard_pop=std_pop,
            multiplier=100_000.0,
            ci_method="dobson",
        )
        # Manual Dobson calculation:
        pi = np.array([0.30, 0.50, 0.20])
        d = np.array([10.0, 30.0, 60.0])
        n = np.array([10_000.0, 20_000.0, 5_000.0])
        dsr_manual = float(np.sum(pi * (d / n)) * 100_000.0)
        var_unscaled = float(np.sum(((pi / n) ** 2) * d))
        se_manual = 100_000.0 * float(np.sqrt(var_unscaled))
        tot_d = 100.0
        o_low = 0.5 * float(stats.chi2.ppf(0.025, df=2.0 * tot_d))
        o_high = 0.5 * float(stats.chi2.ppf(0.975, df=2.0 * (tot_d + 1.0)))
        scale_d = float(np.sqrt((100_000.0**2 * var_unscaled) / tot_d))
        ci_l_man = dsr_manual + scale_d * (o_low - tot_d)
        ci_h_man = dsr_manual + scale_d * (o_high - tot_d)

        r0 = res.table.iloc[0]
        self.assertAlmostEqual(float(r0["estimate"]), dsr_manual, places=8)
        self.assertAlmostEqual(float(r0["se"]), se_manual, places=8)
        self.assertAlmostEqual(float(r0["ci_low"]), ci_l_man, places=8)
        self.assertAlmostEqual(float(r0["ci_high"]), ci_h_man, places=8)

    def test_district_mortality_dsr_and_smr(self) -> None:
        df_dist = ei.datasets.load_district_mortality()
        dsr_res = ei.direct_standardize(
            df_dist,
            events="deaths",
            population="population",
            stratum="age_group",
            group="district",
            standard_pop="who_broad_5",
            multiplier=100_000.0,
        )
        self.assertEqual(len(dsr_res.table), 24)
        self.assertTrue(np.all(dsr_res.table["ci_low"] < dsr_res.table["estimate"]))
        self.assertTrue(np.all(dsr_res.table["estimate"] < dsr_res.table["ci_high"]))

        smr_res = ei.indirect_standardize(
            df_dist,
            events="deaths",
            population="population",
            stratum="age_group",
            group="district",
            output_type="both",
        )
        self.assertEqual(len(smr_res.table), 48)  # 24 SMR + 24 ISR

    def test_need_standardization_mean_preservation_and_horizontal_inequity(self) -> None:
        df = ei.datasets.load_survey_mch(n=500, seed=88)
        svy = ei.SurveyHealthData(df, weights="sample_weight", strata="stratum_id", psu="cluster_id")

        # Nonlinear Poisson log-link standardization must preserve exact weighted sample mean!
        df_std = ei.standardize_health_need(
            svy,
            outcome="outpatient_visits",
            need_vars=["child_age_mo", "female", "chronic_morbidity"],
            non_need_vars=["wealth_score", "mother_edu", "area"],
            categorical=["mother_edu", "area"],
            family="poisson",
            link="log",
        )
        w = df_std["sample_weight"].to_numpy()
        mean_raw = float(np.average(df_std["outpatient_visits"], weights=w))
        mean_is = float(np.average(df_std["indirect_standardized"], weights=w))
        self.assertAlmostEqual(mean_raw, mean_is, places=11)

        # Horizontal Inequity HI > Unstandardized CI when poorer children have higher morbidity!
        hi_res = svy.horizontal_inequity(
            outcome="outpatient_visits",
            rank="wealth_score",
            need_vars=["child_age_mo", "female", "chronic_morbidity"],
            non_need_vars=["wealth_score", "mother_edu", "area"],
            categorical=["mother_edu", "area"],
            method="standard",
            family="poisson",
            link="log",
            bootstrap_reps=40,
            seed=12,
        )
        self.assertEqual(len(hi_res.table), 3)
        ci_unstd = float(hi_res.table["estimate"].iloc[0])
        c_need = float(hi_res.table["estimate"].iloc[1])
        hi_val = float(hi_res.table["estimate"].iloc[2])
        self.assertLess(c_need, 0.0)  # Need concentrated among poorer children
        self.assertGreater(hi_val, ci_unstd)  # Pro-rich horizontal inequity larger once need accounted for!
        self.assertTrue(np.all(hi_res.table["se"] > 0.0))


if __name__ == "__main__":
    unittest.main()
