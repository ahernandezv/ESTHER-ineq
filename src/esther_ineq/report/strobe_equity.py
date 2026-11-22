"""STROBE-Equity (BMJ / JAMA Network Open, 2025) statistical methods & audit generator."""

from __future__ import annotations

from typing import Any

from esther_ineq.report.i18n import SUPPORTED_LANGS, tr


def generate_strobe_equity_note(metadata: dict[str, Any], lang: str = "en") -> str:
    """Generate a concise STROBE-Equity statistical methods and transparency note."""
    lg = lang.lower().strip()
    if lg not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported language `{lang}`. Choose `'en'`, `'es'`, or `'pt'`.")

    outcome = metadata.get("outcome", "outcome")
    dimension = metadata.get("dimension") or metadata.get("rank", "rank")
    measures = metadata.get("measures", ["Inequality index"])
    if isinstance(measures, str):
        measures = [measures]
    measures_str = ", ".join(measures)

    favorable = metadata.get("favorable")
    rank_order = metadata.get("rank_order", "asc")
    data_mode = metadata.get("data_mode", "survey")
    vce_method = metadata.get("vce_method", "if")
    n_obs = metadata.get("n_obs")
    sum_w = metadata.get("sum_weights")
    n_strata = metadata.get("n_strata")
    n_psu = metadata.get("n_psu")
    df_val = metadata.get("df")
    deff = metadata.get("mean_deff")
    small_cells = int(metadata.get("small_cells_under_25", 0) or 0)
    conf_level = float(metadata.get("confidence_level", 0.95)) * 100.0

    pol_text = ""
    if favorable is not None:
        pol_text = f"; {tr('favorable_yes' if favorable else 'favorable_no', lg)}"

    order_desc_map = {
        "en": (
            "ascending from most disadvantaged at 0 to most advantaged at 1"
            if rank_order == "asc"
            else "descending from most advantaged at 0 to most disadvantaged at 1"
        ),
        "es": (
            "ascendente desde el más desfavorecido en 0 hasta el más aventajado en 1"
            if rank_order == "asc"
            else "descendente desde el más aventajado en 0 hasta el más desfavorecido en 1"
        ),
        "pt": (
            "ascendente do mais desfavorecido em 0 ao mais favorecido em 1"
            if rank_order == "asc"
            else "descendente do mais favorecido em 0 ao mais desfavorecido em 1"
        ),
    }

    vce_desc_map = {
        "en": {
            "if": "influence-function linearization with stratified ultimate-cluster variance",
            "convenient": "convenient OLS regression variance",
            "newey": "lag-1 Newey-West HAC variance",
            "bootstrap": "Rao-Wu-Yue rescaled PSU survey bootstrap",
            "delta_mc": "analytical delta method and truncated Monte Carlo simulation",
        },
        "es": {
            "if": "linealización por funciones de influencia con varianza estratificada de conglomerados primarios",
            "convenient": "varianza de regresión conveniente OLS",
            "newey": "varianza Newey-West HAC de rezago 1",
            "bootstrap": "bootstrap muestral reescalado por UPM de Rao-Wu-Yue",
            "delta_mc": "método delta analítico y simulación Monte Carlo truncada",
        },
        "pt": {
            "if": "linearização por funções de influência com variância estratificada de conglomerados primários",
            "convenient": "variância por regressão conveniente OLS",
            "newey": "variância Newey-West HAC de defasagem 1",
            "bootstrap": "bootstrap amostral reescalonado por UPA de Rao-Wu-Yue",
            "delta_mc": "método delta analítico e simulação de Monte Carlo truncada",
        },
    }
    vce_label = vce_desc_map[lg].get(str(vce_method), str(vce_method))

    if lg == "es":
        lines = [
            f"Nota STROBE-Equity: Variable de desenlace `{outcome}`{pol_text}. "
            f"Estratificador `{dimension}` con rango fraccional de punto medio ({order_desc_map['es']}). "
            f"Medidas ({conf_level:.0f}% IC): {measures_str}."
        ]
        if data_mode == "survey":
            svy_parts = []
            if n_obs:
                svy_parts.append(f"n = {n_obs:,}")
            if sum_w is not None:
                svy_parts.append(f"población ponderada = {sum_w:,.1f}")
            if n_strata is not None and n_psu is not None:
                svy_parts.append(f"estratos = {n_strata}, UPM = {n_psu}")
            if df_val is not None:
                svy_parts.append(f"gl = {df_val:.0f}")
            if deff is not None:
                svy_parts.append(f"DEFF medio = {deff:.2f}")
            lines.append(f"Diseño muestral: {', '.join(svy_parts)}; errores estándar vía {vce_label}.")
        else:
            lines.append(f"Datos agregados: inferencia vía {vce_label}.")
    elif lg == "pt":
        lines = [
            f"Nota STROBE-Equity: Variável de desfecho `{outcome}`{pol_text}. "
            f"Estratificador `{dimension}` com posto fracionário de ponto médio ({order_desc_map['pt']}). "
            f"Medidas (IC {conf_level:.0f}%): {measures_str}."
        ]
        if data_mode == "survey":
            svy_parts = []
            if n_obs:
                svy_parts.append(f"n = {n_obs:,}")
            if sum_w is not None:
                svy_parts.append(f"população ponderada = {sum_w:,.1f}")
            if n_strata is not None and n_psu is not None:
                svy_parts.append(f"estratos = {n_strata}, UPA = {n_psu}")
            if df_val is not None:
                svy_parts.append(f"gl = {df_val:.0f}")
            if deff is not None:
                svy_parts.append(f"DEFF médio = {deff:.2f}")
            lines.append(f"Desenho amostral: {', '.join(svy_parts)}; erros padrão via {vce_label}.")
        else:
            lines.append(f"Dados agregados: inferência via {vce_label}.")
    else:
        lines = [
            f"STROBE-Equity note: Outcome `{outcome}`{pol_text}. "
            f"Stratifier `{dimension}` using tie-adjusted midpoint fractional ranks ({order_desc_map['en']}). "
            f"Reported measures ({conf_level:.0f}% CI): {measures_str}."
        ]
        if data_mode == "survey":
            svy_parts = []
            if n_obs:
                svy_parts.append(f"n = {n_obs:,}")
            if sum_w is not None:
                svy_parts.append(f"weighted population = {sum_w:,.1f}")
            if n_strata is not None and n_psu is not None:
                svy_parts.append(f"strata = {n_strata}, PSUs = {n_psu}")
            if df_val is not None:
                svy_parts.append(f"df = {df_val:.0f}")
            if deff is not None:
                svy_parts.append(f"mean DEFF = {deff:.2f}")
            lines.append(f"Survey design: {', '.join(svy_parts)}; standard errors via {vce_label}.")
        else:
            lines.append(f"Aggregated data: inference via {vce_label}.")

    if small_cells > 0:
        lines.append(tr("small_cell_warn", lg, k=small_cells))

    return " ".join(lines)
