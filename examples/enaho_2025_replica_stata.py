"""Complex-survey inequality analysis example replicating Stata workflows with `esther_ineq`."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import esther_ineq as ei


def run_enaho_example(dta_path: str | Path, fig_dir: Path | None = None) -> None:
    """Run prevalence, WHO summary measures, Erreygers CI, curves, and equiplot on ENAHO data."""
    df_num = pd.read_stata(dta_path, convert_categoricals=False)
    df_lbl = pd.read_stata(dta_path, convert_categoricals=True)

    df = df_num.copy()
    df["cloro"] = np.where(
        df["p110a"] == 1,
        1.0,
        np.where(df["p110a"].isin([2, 3]), 0.0, np.nan),
    )
    df["area_label"] = df_lbl["area"].astype(str)
    df["regionnat"] = df_lbl["regionnat"].astype(str)
    df["dpto"] = df_lbl["dpto"].astype(str)

    # Create survey-weighted expenditure quintiles matching Stata `xtile ... [pw=factor07], nq(5)`
    df["quintile"] = ei.xtile(
        df["gasto_mens_pc"],
        weights=df["factor07"],
        n_quantiles=5,
        labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
    )

    svy = ei.SurveyHealthData(
        df,
        weights="factor07",
        strata="estrato",
        psu="conglome",
    )

    print(svy.mean("cloro", scale=100.0).to_markdown(include_strobe=False))
    print()
    print(svy.mean("cloro", by="quintile", scale=100.0).to_markdown(include_strobe=False))
    print()
    print(
        svy.who_summary(
            outcome="cloro",
            dimension="quintile",
            measures=["d", "r", "par", "paf", "sii", "rii", "aci", "rci"],
            ordered=True,
            favorable=True,
            scale=100.0,
        ).to_markdown()
    )
    print()
    print(
        svy.concentration_index(
            outcome="cloro",
            rank="gasto_mens_pc",
            method="erreygers",
            by="regionnat",
            favorable=True,
        ).to_markdown()
    )

    if fig_dir is not None:
        fig_dir.mkdir(parents=True, exist_ok=True)
        cres_reg = svy.curve(
            outcome="cloro",
            rank="gasto_mens_pc",
            by="regionnat",
            n_grid=41,
        )
        fig_c, _ = cres_reg.plot(palette="lancet", figsize=(7.0, 6.4))
        fig_c.savefig(fig_dir / "enaho_2025_curves_en.png", dpi=180, bbox_inches="tight")
        plt.close(fig_c)

        fig_eq, _ = svy.equiplot(
            outcome="cloro",
            subgroup="quintile",
            by="dpto",
            scale=100.0,
            favorable=True,
            palette="pelotas",
            figsize=(9.2, 11.2),
        )
        fig_eq.savefig(fig_dir / "enaho_2025_equiplot_en.png", dpi=180, bbox_inches="tight")
        plt.close(fig_eq)


if __name__ == "__main__":
    sample_path = Path("ENAHO_2025_agua_clorada.dta")
    if sample_path.exists():
        run_enaho_example(sample_path, fig_dir=Path("outputs"))
