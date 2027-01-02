"""Profit against the level of trip-frequency uncertainty, from analyze-uncertainty-cost.py.

Usage: python scripts/plot-uncertainty-cost.py --input uncertainty_cost.json --output FIGURE.pdf
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42,
})
INK, GRID = "#333333", "#e3e3e3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    entries = json.loads(Path(args.input).read_text())["deterministic_menu"]
    spreads = sorted(entries, key=float)
    x = [float(s) for s in spreads]
    curves = (
        ("Designed under uncertainty", "#2a78d6", "o", "-", True, [entries[s]["optimal_profit"] for s in spreads]),
        ("Deterministic, fees re-optimized", "#1baf7a", "s", "--", False, [entries[s]["fees_repaired"]["profit"] for s in spreads]),
        ("Deterministic", "#eb6834", "^", "-", True, [entries[s]["as_designed"]["profit"] for s in spreads]),
    )
    figure, axes = plt.subplots(figsize=(3.0, 2.35))
    axes.axvline(1, ymin=0.3, color="#999999", linewidth=0.7, linestyle=":", zorder=1)
    for label, color, marker, line, filled, y in curves:
        axes.plot(x, y, color=color, marker=marker, linestyle=line, linewidth=1.2,
                  markersize=4 if filled else 7, markerfacecolor=color if filled else "none",
                  markeredgecolor=color, markeredgewidth=0.9, label=label, clip_on=False, zorder=3)
    axes.set(xlim=(-0.05, 1.55), ylim=(0, 21), xticks=[0, 0.25, 0.5, 0.75, 1, 1.25, 1.5], yticks=[0, 5, 10, 15, 20])
    axes.set_xticklabels(["0", "0.25", "0.5", "0.75", "1", "1.25", "1.5"])
    axes.set_xlabel("Uncertainty level $s$")
    axes.set_ylabel("Profit (USD per traveler per month)")
    axes.grid(axis="y", color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color("#999999")
    axes.tick_params(color="#999999", labelcolor=INK, length=2.5)
    axes.legend(loc="lower left", frameon=False, fontsize=7.5, handlelength=2.2, borderaxespad=0.2)
    figure.tight_layout(pad=0.3)
    figure.savefig(args.output)
    figure.savefig(Path(args.output).with_suffix(".png"), dpi=300)


if __name__ == "__main__":
    main()
