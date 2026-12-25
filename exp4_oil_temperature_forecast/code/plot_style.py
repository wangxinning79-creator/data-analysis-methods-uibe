"""Shared, restrained plotting style for the report figures."""
from __future__ import annotations

import matplotlib as mpl


NAVY = "#1F4E79"
TEAL = "#2A9D8F"
ORANGE = "#D97757"
AMBER = "#E9A23B"
GRAY = "#6B7280"
LIGHT = "#D9E2F3"
PALE_RED = "#F6D5CC"
PALE_BLUE = "#DCE6F1"


def use_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 110,
            "savefig.dpi": 240,
            "axes.edgecolor": "#9CA3AF",
            "axes.linewidth": 0.7,
            "axes.labelcolor": "#1F2937",
            "text.color": "#1F2937",
            "xtick.color": "#4B5563",
            "ytick.color": "#4B5563",
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
