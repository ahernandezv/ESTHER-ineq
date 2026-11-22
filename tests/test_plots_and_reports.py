"""Tests for Matplotlib & Plotly visualizations, STROBE-Equity notes, and EN/ES/PT exports."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import esther_ineq as ei


class TestPlotsAndReports(unittest.TestCase):
    def tearDown(self) -> None:
        plt.close("all")

    def test_all_five_plot_families_matplotlib_and_plotly(self) -> None:
        df = ei.datasets.load_survey_mch(n=400, seed=10)
        svy = ei.SurveyHealthData(df, weights="sample_weight", strata="stratum_id", psu="cluster_id")

        # 1. Equiplot with pattern diagnostic + Stata-style wide columns & sorting
        fig1, ax1 = svy.equiplot(
            outcome="full_immunization",
            subgroup="wealth_quintile",
            by="region",
            scale=100.0,
            diagnose_pattern=True,
            sort_by="gap",
            lang="es",
        )
        self.assertIsNotNone(fig1)

        wide_df = (
            df.groupby(["region", "wealth_quintile"], observed=True)["full_immunization"]
            .mean()
            .unstack("wealth_quintile")
            .reset_index()
        )
        q_cols = [c for c in wide_df.columns if c != "region"]
        wide_df.columns = ["region"] + [f"Q{c}" for c in q_cols]
        fig_w, ax_w = ei.equiplot(
            wide_df,
            columns=[f"Q{c}" for c in q_cols],
            by="region",
            outcome="full_immunization",
            subgroup="wealth_quintile",
            scale=100.0,
            sort_by="max",
        )
        self.assertIsNotNone(fig_w)

        # 2. Concentration Curve with simultaneous bands
        cres = svy.curve("stunting", rank="wealth_score", by="area", simultaneous_bands=True)
        fig2, ax2 = cres.plot(lang="pt")
        self.assertIsNotNone(fig2)

        # 3. SII/RII Gradient plot
        df_w = ei.datasets.load_who_disaggregated(dimension="wealth")
        gdata = ei.GroupedHealthData(
            df_w, subgroup="subgroup", estimate="estimate", se="se", population="population", scale=100.0
        )
        fig3, ax3 = ei.plot_sii_gradient(gdata, lang="es")
        self.assertIsNotNone(fig3)

        # 4. Decomposition plot
        dec = svy.decompose_wagstaff(
            formula="stunting ~ C(mother_edu) + C(area) + improved_sanitation",
            rank="wealth_score",
            method="erreygers",
            bootstrap_reps=15,
        )
        fig4, ax4 = dec.plot(lang="es")
        self.assertIsNotNone(fig4)

        # 5. Funnel plot with Spiegelhalter overdispersion
        df_dist = ei.datasets.load_district_mortality()
        dsr_res = ei.direct_standardize(
            df_dist, events="deaths", population="population", stratum="age_group", group="district", standard_pop="who_broad_5"
        )
        fig5, ax5 = ei.funnel_plot(dsr_res, overdispersion=True, lang="en")
        self.assertIsNotNone(fig5)

        # Optional Plotly interactive checks (plotly is installed in env)
        fig_p1 = svy.equiplot(
            outcome="full_immunization", subgroup="wealth_quintile", backend="plotly", lang="es"
        )
        self.assertTrue(hasattr(fig_p1, "to_html"))
        fig_p2 = cres.plot(backend="plotly", lang="en")
        self.assertTrue(hasattr(fig_p2, "to_html"))

    def test_trilingual_exporters_markdown_latex_html_excel_word(self) -> None:
        df = ei.datasets.load_survey_mch(n=300, seed=15)
        svy = ei.SurveyHealthData(df, weights="sample_weight", strata="stratum_id", psu="cluster_id")
        res = svy.sii_rii("stunting", rank="wealth_quintile", favorable=False, scale=100.0)

        for lg in ("en", "es", "pt"):
            md = res.to_markdown(lang=lg)
            tex = res.to_latex(lang=lg, include_strobe=True)
            htm = res.to_html(lang=lg)
            note = res.strobe_equity_note(lang=lg)
            self.assertIn("inequality", md.lower())
            self.assertIn(r"\toprule", tex)
            self.assertIn("<table", htm)
            self.assertIn("STROBE-Equity", note)

        with tempfile.TemporaryDirectory() as tmpdir:
            xlsx_path = Path(tmpdir) / "sii_report.xlsx"
            docx_path = Path(tmpdir) / "sii_report.docx"

            res.to_excel(xlsx_path, lang="es")
            res.to_word(docx_path, lang="es")

            self.assertTrue(xlsx_path.exists() and xlsx_path.stat().st_size > 1000)
            self.assertTrue(docx_path.exists() and docx_path.stat().st_size > 500)
            with zipfile.ZipFile(docx_path, "r") as zf:
                self.assertIn("word/document.xml", zf.namelist())


if __name__ == "__main__":
    unittest.main()
