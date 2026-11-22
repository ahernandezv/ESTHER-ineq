"""Golden verification of Wagstaff, RIF-I-OLS, and RIF-Oaxaca decompositions."""

from __future__ import annotations

import unittest

import numpy as np

import esther_ineq as ei


class TestDecompositions(unittest.TestCase):
    def test_wagstaff_reference_category_invariance_and_100pct_sum(self) -> None:
        df = ei.datasets.load_survey_mch(n=500, seed=55)
        svy = ei.SurveyHealthData(df, weights="sample_weight", strata="stratum_id", psu="cluster_id")

        dec_base1 = svy.decompose_wagstaff(
            formula="stunting ~ C(mother_edu, base='None/Primary') + C(region, base='Coast') + improved_sanitation + child_age_mo",
            rank="wealth_score",
            method="erreygers",
            bootstrap_reps=25,
            seed=9,
        )
        dec_base2 = svy.decompose_wagstaff(
            formula="stunting ~ C(mother_edu, base='Higher') + C(region, base='Jungle') + improved_sanitation + child_age_mo",
            rank="wealth_score",
            method="erreygers",
            bootstrap_reps=0,
        )

        # 1. Total factor contributions + residual must equal total Erreygers index to 14 decimals
        tot_idx = float(dec_base1.overall_summary["estimate"].iloc[0])
        sum_contribs = float(dec_base1.contributions["contribution"].sum())
        self.assertAlmostEqual(tot_idx, sum_contribs, places=13)
        self.assertAlmostEqual(float(dec_base1.contributions["pct_share"].sum()), 100.0, places=10)

        # 2. Factor contributions of `mother_edu` and `region` MUST be 100% invariant to base category!
        c1 = dec_base1.contributions.set_index("factor")["contribution"]
        c2 = dec_base2.contributions.set_index("factor")["contribution"]
        for fname in ["mother_edu", "region", "improved_sanitation", "child_age_mo", "Residual"]:
            self.assertAlmostEqual(float(c1[fname]), float(c2[fname]), places=12, msg=f"Invariance failed for {fname}")

        self.assertTrue(np.all(dec_base1.contributions["se"] > 0.0))

    def test_wagstaff_nonlinear_logit_ame(self) -> None:
        df = ei.datasets.load_survey_mch(n=400, seed=61)
        svy = ei.SurveyHealthData(df, weights="sample_weight", strata="stratum_id", psu="cluster_id")
        dec_nl = svy.decompose_wagstaff(
            formula="full_immunization ~ C(mother_edu) + C(area) + wealth_score",
            rank="wealth_score",
            method="wagstaff",
            family="binomial",
            link="logit",
            marginal_effects="ame",
            bootstrap_reps=20,
        )
        tot_w = float(dec_nl.overall_summary["estimate"].iloc[0])
        self.assertAlmostEqual(tot_w, float(dec_nl.contributions["contribution"].sum()), places=12)

    def test_bivariate_rif_ols_and_oaxaca_rif(self) -> None:
        df = ei.datasets.load_survey_mch(n=600, seed=2026)
        svy = ei.SurveyHealthData(df, weights="sample_weight", strata="stratum_id", psu="cluster_id")

        rif_res = svy.decompose_rif(
            formula="stunting ~ C(mother_edu) + C(area) + improved_sanitation + child_age_mo",
            rank="wealth_score",
            method="erreygers",
            vce="if",
        )
        # By OLS intercept property, sum(x_bar_k * gamma_k) == mean_w(RIF) == Erreygers Index!
        target_e = float(rif_res.overall_summary["estimate"].iloc[0])
        sum_rif_contrib = float(rif_res.contributions["contribution"].sum())
        self.assertAlmostEqual(target_e, sum_rif_contrib, places=12)
        self.assertTrue(np.all(rif_res.contributions["se"] > 0.0))

        # Two-group RIF-Oaxaca across survey waves (2018 vs 2025)
        oax_std = svy.decompose_oaxaca_rif(
            formula="stunting ~ C(mother_edu) + C(area) + improved_sanitation + child_age_mo",
            rank="wealth_score",
            group="survey_wave",
            group_levels=(2018, 2025),
            method="erreygers",
            reweight=False,
            bootstrap_reps=25,
            seed=3,
        )
        ov = oax_std.overall_summary
        i0, i1, tot_d, exp_d, unexp_d = ov["estimate"].iloc[:5]
        self.assertAlmostEqual(i1 - i0, tot_d, places=13)
        self.assertAlmostEqual(exp_d + unexp_d, tot_d, places=12)
        self.assertAlmostEqual(float(oax_std.contributions["contribution"].sum()), tot_d, places=12)

        # IPW Reweighted RIF-Oaxaca (`reweight=True`)
        oax_rw = svy.decompose_oaxaca_rif(
            formula="stunting ~ C(mother_edu) + C(area) + improved_sanitation + child_age_mo",
            rank="wealth_score",
            group="survey_wave",
            group_levels=(2018, 2025),
            method="erreygers",
            reweight=True,
            bootstrap_reps=20,
            seed=3,
        )
        ov_rw = oax_rw.overall_summary
        self.assertAlmostEqual(
            float(ov_rw["estimate"].iloc[3] + ov_rw["estimate"].iloc[4]),
            float(ov_rw["estimate"].iloc[2]),
            places=12,
        )


if __name__ == "__main__":
    unittest.main()
