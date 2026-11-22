"""Verification of SII & RII estimators (`logit_marginal`, `moreno_betancur`, `linear`, and grouped)."""

from __future__ import annotations

import unittest

import numpy as np

import esther_ineq as ei


class TestSIIRII(unittest.TestCase):
    def test_rank_order_symmetry_asc_vs_desc(self) -> None:
        df = ei.datasets.load_survey_mch(n=600, seed=19)
        svy = ei.SurveyHealthData(df, weights="sample_weight", strata="stratum_id", psu="cluster_id")

        for method in ["logit_marginal", "moreno_betancur", "linear"]:
            res_asc = svy.sii_rii(
                "full_immunization",
                rank="wealth_quintile",
                method=method,
                rank_order="asc",
                favorable=True,
                scale=100.0,
            )
            res_desc = svy.sii_rii(
                "full_immunization",
                rank="wealth_quintile",
                method=method,
                rank_order="desc",
                favorable=True,
                scale=100.0,
            )
            sii_asc, rii_asc = res_asc.table["estimate"].iloc[0], res_asc.table["estimate"].iloc[1]
            sii_desc, rii_desc = res_desc.table["estimate"].iloc[0], res_desc.table["estimate"].iloc[1]

            self.assertAlmostEqual(sii_asc, -sii_desc, places=8, msg=f"SII symmetry failed for {method}")
            self.assertAlmostEqual(rii_asc, 1.0 / rii_desc, places=8, msg=f"RII symmetry failed for {method}")
            self.assertGreater(sii_asc, 0.0)
            self.assertGreater(rii_asc, 1.0)

    def test_covariate_adjusted_g_computation_and_stratum_ridit(self) -> None:
        df = ei.datasets.load_survey_mch(n=500, seed=21)
        svy = ei.SurveyHealthData(df, weights="sample_weight", strata="stratum_id", psu="cluster_id")
        res = svy.sii_rii(
            outcome="stunting",
            rank="wealth_score",
            covariates=["child_age_mo", "female", "area"],
            categorical=["area"],
            strata_for_ridit="region",
            favorable=False,
        )
        self.assertLess(res.table["estimate"].iloc[0], 0.0)  # Stunting concentrated in poorer children
        self.assertLess(res.table["estimate"].iloc[1], 1.0)
        self.assertTrue(np.all(res.table["se"] > 0.0))

        # Verify ordered string categorical quintiles (`labels=['Q1'..'Q5']`) match numeric codes identically
        df_q = df.copy()
        df_q["q_num"] = ei.xtile(df_q["wealth_score"], weights=df_q["sample_weight"], n_quantiles=5)
        df_q["q_cat"] = ei.xtile(
            df_q["wealth_score"],
            weights=df_q["sample_weight"],
            n_quantiles=5,
            labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
        )
        svy_q = ei.SurveyHealthData(df_q, weights="sample_weight", strata="stratum_id", psu="cluster_id")
        r_num = svy_q.sii_rii("full_immunization", rank="q_num", scale=100.0)
        r_cat = svy_q.sii_rii("full_immunization", rank="q_cat", scale=100.0)
        np.testing.assert_allclose(r_num.table["estimate"], r_cat.table["estimate"], atol=1e-12)

    def test_grouped_sii_rii_logit_and_wls(self) -> None:
        df_w = ei.datasets.load_who_disaggregated(dimension="wealth")
        gdata = ei.GroupedHealthData(
            df_w,
            subgroup="subgroup",
            estimate="estimate",
            se="se",
            population="population",
            ordered=True,
            favorable=True,
            scale=100.0,
        )
        res_log = gdata.sii_rii(method="logit_marginal", n_sim=500)
        res_lin = gdata.sii_rii(method="linear", n_sim=500)
        self.assertGreater(res_log.table["estimate"].iloc[0], 20.0)
        self.assertGreater(res_lin.table["estimate"].iloc[0], 20.0)
        self.assertGreater(res_log.table["estimate"].iloc[1], 1.2)


if __name__ == "__main__":
    unittest.main()
