"""Editorial & colorblind-safe palettes and journal styling for `ESTHER-ineq`."""

from __future__ import annotations

from typing import Any

PALETTES: dict[str, list[str]] = {
    # Pelotas ICEH (equidade.org) inspired warm-gold (Q1 poorest) -> deep slate-navy (Q5 richest)
    "pelotas": [
        "#D97706",  # Q1 (Amber-ochre)
        "#EA580C",  # Q2
        "#94A3B8",  # Q3 (Neutral slate)
        "#2563EB",  # Q4
        "#0F172A",  # Q5 (Deep navy)
        "#0D9488",
        "#7C3AED",
    ],
    # WHO Health Inequality Monitor (HEAT) palette
    "who": [
        "#0072B2",
        "#009E73",
        "#E69F00",
        "#D55E00",
        "#CC79A7",
        "#56B4E9",
        "#334155",
    ],
    # Lancet / medical journal editorial palette
    "lancet": [
        "#00468B",
        "#ED0000",
        "#42B540",
        "#0099B4",
        "#925E9F",
        "#FDAF91",
        "#AD002A",
    ],
    # Universal Okabe-Ito colorblind-safe palette
    "okabe_ito": [
        "#E69F00",
        "#56B4E9",
        "#009E73",
        "#F0E442",
        "#0072B2",
        "#D55E00",
        "#CC79A7",
        "#000000",
    ],
}


def get_palette(name: str = "pelotas", n: int | None = None) -> list[str]:
    """Retrieve a named color palette cycled or truncated to `n` colors."""
    key = name.lower().strip()
    if key not in PALETTES:
        raise ValueError(f"Unknown palette `{name}`. Choose from {sorted(PALETTES.keys())}.")
    base = PALETTES[key]
    if n is None or n <= len(base):
        return base[:n] if n is not None else list(base)
    reps = (n + len(base) - 1) // len(base)
    return (base * reps)[:n]


def apply_editorial_style(ax: Any) -> None:
    """Apply clean medical-journal axis styling (despined top/right, subtle grid)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B", labelsize=9.5)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
