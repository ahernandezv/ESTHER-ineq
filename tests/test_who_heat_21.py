"""Golden verification of all 21 WHO Health Inequality Monitor (`healthequal` / HEAT) measures."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

import esther_ineq as ei
from esther_ineq.measures.who_heat import ALL_ORDERED_MEASURES, ALL_UNORDERED_MEASURES


class TestWHOHeat21Measures(unittest.TestCase):
    def test_all_21_measures_on_grouped_ordered_data(self) -> None:
        df_w = ei.datasets.load_who_disaggregated(dimension="wealth")
        gdata = ei.GroupedHealthData(
            df_w,
            subgroup="subgroup",
            estimate="estimate",
            se="se",
            population="population",
            subgroup_order="subgroup_order",
            ordered=True,
            favorable=True,
            scale=100.0,
            sample_size="sample_size",
        )
        res = gdata.who_summary(measures="all", n_sim=500, seed=101)
        self.assertEqual(len(res.table), 21)
        self.assertEqual(len(ALL_ORDERED_MEASURES), 21)
        self.assertTrue(np.all(np.isfinite(res.table["estimate"])))
        self.assertTrue(np.all(res.table["se"] > 0))

        # Verify exact closed-form values for D, R, PAR, PAF, BGV
        y = df_w["estimate"].to_numpy()
        p = df_w["population"].to_numpy() / df_w["population"].sum()
        mu = float(np.sum(p * y))
        est_map = dict(zip(ALL_ORDERED_MEASURES, res.table["estimate"].to_numpy()))

        self.assertAlmostEqual(est_map["d"], y[-1] - y[0], places=10)
        self.assertAlmostEqual(est_map["r"], y[-1] / y[0], places=10)
        self.assertAlmostEqual(est_map["par"], y[-1] - mu, places=10)
        self.assertAlmostEqual(est_map["paf"], ((y[-1] - mu) / mu) * 100.0, places=10)
        self.assertAlmostEqual(est_map["bgv"], float(np.sum(p * (y - mu) ** 2)), places=10)
        self.assertAlmostEqual(est_map["mdmw"], float(np.sum(p * np.abs(y - mu))), places=10)
        self.assertAlmostEqual(est_map["mdmu"], float(np.mean(np.abs(y - mu))), places=10)

    def test_unordered_17_measures_and_polarity_guardrail(self) -> None:
        df_r = ei.datasets.load_who_disaggregated(dimension="region")
        g_no_pol = ei.GroupedHealthData(
            df_r,
            subgroup="subgroup",
            estimate="estimate",
            se="se",
            population="population",
            ordered=False,
            favorable=None,
            scale=100.0,
        )
        with self.assertRaises(ValueError):
            g_no_pol.who_summary(measures="all")

        res_unord = g_no_pol.who_summary(
            measures="all", favorable=True, reference_group="Metropolitan", n_sim=300
        )
        self.assertEqual(len(res_unord.table), len(ALL_UNORDERED_MEASURES))
        self.assertTrue(np.all(np.isfinite(res_unord.table["estimate"])))

    def test_all_21_measures_on_complex_survey_microdata_with_small_cell_warning(self) -> None:
        df = ei.datasets.load_survey_mch(n=500, seed=33)
        svy = ei.SurveyHealthData(df, weights="sample_weight", strata="stratum_id", psu="cluster_id")
        res = svy.who_summary(
            outcome="full_immunization",
            dimension="wealth_quintile",
            ordered=True,
            favorable=True,
            scale=100.0,
            n_sim=300,
        )
        self.assertEqual(len(res.table), 21)
        self.assertTrue(np.all(np.isfinite(res.table["estimate"])))

        # Create a sparse subgroup (< 25 obs) and verify STROBE-Equity small-cell warning triggers
        df_sparse = df.copy()
        df_sparse.loc[df_sparse.index[:10], "region"] = "Tiny_Island"
        svy_sp = ei.SurveyHealthData(df_sparse, weights="sample_weight", strata="stratum_id", psu="cluster_id")
        res_sp = svy_sp.who_summary(
            outcome="stunting",
            dimension="region",
            ordered=False,
            favorable=False,
            scale=100.0,
            n_sim=200,
        )
        self.assertGreaterEqual(res_sp.metadata["small_cells_under_25"], 1)
        self.assertIn("25", res_sp.strobe_equity_note(lang="es"))


if __name__ == "__main__":
    unittest.main()
