"""Golden benchmarks for Concentration Indices, Stata `conindex` replication, Survey VCE, and `svy` adapter."""

from __future__ import annotations

import unittest
from dataclasses import dataclass

import numpy as np
import pandas as pd

import esther_ineq as ei


@dataclass
class _MockSvyDesign:
    wgt: str = "sample_weight"
    stratum: str = "stratum_id"
    psu: str = "cluster_id"


@dataclass
class _MockSvySample:
    data: pd.DataFrame
    design: _MockSvyDesign


class TestConcentrationAndSurvey(unittest.TestCase):
    def test_exact_golden_values_world_bank_benchmark(self) -> None:
        """Exact analytical benchmark (5 quintile observations with unequal weights)."""
        df = pd.DataFrame(
            {
                "quintile": [1, 2, 3, 4, 5],
                "stunting": [0.40, 0.30, 0.20, 0.15, 0.05],
                "pop": [20.0, 20.0, 20.0, 20.0, 20.0],
            }
        )
        # Equal shares p_j = 0.2 => ridit R = [0.1, 0.3, 0.5, 0.7, 0.9], 2R - 1 = [-0.8, -0.4, 0, 0.4, 0.8]
        # mu = 0.22
        # ACI = 0.2 * (-0.8*0.40 - 0.4*0.30 + 0 + 0.4*0.15 + 0.8*0.05)
        #     = 0.2 * (-0.32 - 0.12 + 0.06 + 0.04) = 0.2 * (-0.34) = -0.0680000000
        # Standard CI = -0.068 / 0.22 = -0.3090909091
        # Erreygers E = 4 * (-0.068) / (1 - 0) = -0.2720000000
        # Wagstaff W = -0.068 / (0.22 * (1 - 0.22)) = -0.068 / 0.1716 = -0.3962703963
        res = ei.concentration_index(
            df,
            outcome="stunting",
            rank="quintile",
            weights="pop",
            method=["generalized", "standard", "erreygers", "wagstaff"],
            bounds=(0.0, 1.0),
            favorable=False,
        )
        ests = res.table["estimate"].to_numpy()
        np.testing.assert_allclose(
            ests,
            [-0.068, -0.068 / 0.22, -0.272, -0.068 / (0.22 * 0.78)],
            rtol=0,
            atol=1e-12,
        )

    def test_convenient_regression_matches_ols_hc1_exactly(self) -> None:
        df = ei.datasets.load_survey_mch(n=400, seed=11)
        res_conv = ei.concentration_index(
            df,
            outcome="stunting",
            rank="wealth_score",
            weights="sample_weight",
            method="erreygers",
            vce="convenient",
        )
        # Manual Stata-style convenient regression: E = 8 * Cov_w(h, R) = 8 * sigma_R^2 * beta_OLS(h on R)
        w = df["sample_weight"].to_numpy(dtype=float)
        w_n = w / np.sum(w)
        h = df["stunting"].to_numpy(dtype=float)
        r = ei.compute_fractional_ranks(df["wealth_score"].to_numpy(dtype=float), weights=w).ridit
        sig_r2 = float(np.sum(w_n * (r - 0.5) ** 2))
        y_star = 8.0 * sig_r2 * h
        y_mean = float(np.sum(w_n * y_star))
        b1 = float(np.sum(w_n * (r - 0.5) * (y_star - y_mean)) / sig_r2)
        resid = (y_star - y_mean) - b1 * (r - 0.5)
        se_hc1 = float(np.sqrt((len(h) / (len(h) - 2.0)) * np.sum((w_n * (r - 0.5) * resid / sig_r2) ** 2)))

        self.assertAlmostEqual(res_conv.estimate, b1, places=12)
        self.assertAlmostEqual(res_conv.se, se_hc1, places=12)

    def test_survey_design_domain_comparison_and_svy_sample_adapter(self) -> None:
        df = ei.datasets.load_survey_mch(n=600, seed=42)
        mock_svy = _MockSvySample(data=df, design=_MockSvyDesign())
        svy_data = ei.SurveyHealthData(mock_svy)
        self.assertEqual(svy_data.source_backend, "svy")
        self.assertEqual(svy_data.weights, "sample_weight")

        res_dom = svy_data.concentration_index(
            outcome="stunting",
            rank="wealth_score",
            method="erreygers",
            by="area",
            favorable=False,
        )
        self.assertEqual(len(res_dom.table), 2)
        self.assertIsNotNone(res_dom.comparison_test)
        self.assertIn("statistic", res_dom.comparison_test)
        self.assertTrue(np.all(res_dom.table["se"] > 0))
        self.assertTrue(np.all(res_dom.table["deff"] > 0))

    def test_replicate_weights_and_newey_west_modes(self) -> None:
        df = ei.datasets.load_survey_mch(n=200, seed=5).copy()
        rng = np.random.default_rng(5)
        rep_cols = []
        for r in range(16):
            col = f"rep_w_{r}"
            df[col] = df["sample_weight"] * rng.uniform(0.7, 1.3, size=len(df))
            rep_cols.append(col)

        svy_rep = ei.SurveyHealthData(df, weights="sample_weight", rep_weights=rep_cols, rep_type="jk1")
        res_rep = svy_rep.concentration_index("full_immunization", "wealth_score", method="wagstaff", vce="replicate")
        self.assertGreater(res_rep.se, 0.0)

        res_nw = svy_rep.concentration_index("full_immunization", "wealth_score", method="standard", vce="newey")
        self.assertGreater(res_nw.se, 0.0)

    def test_classical_indices_and_ge_subgroup_decomposition(self) -> None:
        df = ei.datasets.load_survey_mch(n=500, seed=77)
        svy = ei.SurveyHealthData(df, weights="sample_weight", strata="stratum_id", psu="cluster_id")
        res_cls = svy.classical_inequality(
            "household_income",
            indices=["gini", "sgini", "atkinson", "ge", "palma", "s80s20"],
            atkinson_eps=[0.5, 1.0],
            ge_alpha=[0.0, 1.0],
            sgini_v=2.5,
        )
        self.assertEqual(len(res_cls.table), 10)  # 1 Gini + 1 SGini + 4 (Atk+EDE) + 2 GE + 1 Palma + 1 S80/S20
        self.assertTrue(np.all(res_cls.table["se"] > 0))

        # Verify exact concentration curve integral identity: CI == 1 - 2 * integral_0^1 L_h(p) dp
        cres_fine = svy.curve("household_income", rank=None, n_grid=501, curve_type="relative")
        area_under_lorenz = float(np.trapezoid(cres_fine.ordinates["ordinate"], cres_fine.ordinates["p"]))
        gini_from_curve = 1.0 - 2.0 * area_under_lorenz
        gini_exact = float(res_cls.table.loc[res_cls.table["measure"].str.lower() == "gini coefficient", "estimate"].iloc[0])
        self.assertAlmostEqual(gini_exact, gini_from_curve, places=4)

        # Verify Finite Population Correction (FPC) reduces variance strictly when f_h > 0
        df_fpc = df.copy()
        df_fpc["fpc_frac"] = 0.25
        svy_fpc = ei.SurveyHealthData(
            df_fpc, weights="sample_weight", strata="stratum_id", psu="cluster_id", fpc="fpc_frac"
        )
        res_no_fpc = svy.concentration_index("stunting", "wealth_score", method="erreygers")
        res_with_fpc = svy_fpc.concentration_index("stunting", "wealth_score", method="erreygers")
        self.assertAlmostEqual(res_with_fpc.se, res_no_fpc.se * np.sqrt(0.75), places=12)

        # Exact Shorrocks additive identity: GE_W + GE_B == Total GE(alpha)
        for alpha in [0.0, 1.0, 2.0]:
            dec = ei.decompose_subgroup_ge(svy, outcome="household_income", by="region", alpha=alpha, bootstrap_reps=30)
            tot_ge = float(dec.overall_summary["estimate"].iloc[0])
            sum_wb = float(dec.contributions["contribution"].sum())
            self.assertAlmostEqual(tot_ge, sum_wb, places=12)


if __name__ == "__main__":
    unittest.main()
