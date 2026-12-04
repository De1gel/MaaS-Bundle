"""Draw the line-based Sioux Falls transit instance on the usual schematic layout.

Usage: PYTHONPATH=src python scripts/plot-sioux-falls-transit-network.py OUT.pdf
The figure is drawn at its printed size (about 0.4 of the text width).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from maas_bundle.examples import sioux_falls_transit as T
from maas_bundle.examples.sioux_falls import build_sioux_falls_graph

out = Path(sys.argv[1])
# Schematic layout commonly used for the Sioux Falls network (not geographic).
POS = {1: (0, 7), 2: (3, 7), 3: (0, 6), 4: (1, 6), 5: (2, 6), 6: (3, 6),
       9: (2, 5), 8: (3, 5), 7: (4, 5), 12: (0, 4), 11: (1, 4), 10: (2, 4),
       16: (3, 4), 18: (4, 4), 17: (3, 3.3), 14: (1, 2.6), 15: (2, 2.6), 19: (3, 2.6),
       23: (1, 1.6), 22: (2, 1.6), 13: (0, 0.6), 24: (1, 0.6), 21: (2, 0.6), 20: (3, 0.6)}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, ROAD = "#1f1f1f", "#bdbdbd"
LW, STEP, FONT = 2.3, 0.095, 8.0
STYLE = {"metro": dict(ls="-", lw=LW), "bus": dict(ls=(0, (1.9, 1.1)), lw=LW)}
XLIM, YLIM = (-0.27, 4.27), (0.33, 7.27)
WIDTH = 2.75

plt.rcParams.update({"font.size": FONT, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "STIXGeneral"]})
height = WIDTH * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
fig = plt.figure(figsize=(WIDTH, height))
ax = fig.add_axes([0, 0, 1, 1])
for a, b in {tuple(sorted(e)) for e in build_sioux_falls_graph().edges()}:
    ax.plot(*zip(POS[a], POS[b]), color=ROAD, lw=1.3, zorder=1, solid_capstyle="round")
used, count = {}, {"metro": 0, "bus": 0}
for _line, mode, _freq, stops, _times in T.TRANSIT_LINES:
    color = COLORS[count[mode]]
    count[mode] += 1
    for a, b in zip(stops[:-1], stops[1:]):
        key = tuple(sorted((a, b)))
        k = used.get(key, 0)
        used[key] = k + 1
        shift = (k + 1) // 2 * (1 if k % 2 else -1) if k else 0
        (x1, y1), (x2, y2) = POS[key[0]], POS[key[1]]
        dx, dy = x2 - x1, y2 - y1
        norm = np.hypot(dx, dy)
        ox, oy = -dy / norm * STEP * shift, dx / norm * STEP * shift
        ax.plot([x1 + ox, x2 + ox], [y1 + oy, y2 + oy], color=color, zorder=3,
                solid_capstyle="round", dash_capstyle="butt", **STYLE[mode])
for n, (x, y) in POS.items():
    ax.scatter(x, y, s=120, color="white", edgecolor=INK, linewidth=0.7, zorder=5)
    ax.text(x, y, str(n), ha="center", va="center_baseline", fontsize=FONT, color=INK, zorder=6)
handles = [Line2D([], [], color=INK, **STYLE["metro"], label="Metro line"),
           Line2D([], [], color=INK, **STYLE["bus"], label="Bus line"),
           Line2D([], [], color=ROAD, lw=1.3, label="Road link")]
ax.legend(handles=handles, loc="center", bbox_to_anchor=(1.6, 6.5), bbox_transform=ax.transData,
          frameon=False, fontsize=FONT, handlelength=2.6, labelspacing=0.35, borderpad=0)
ax.set_xlim(*XLIM)
ax.set_ylim(*YLIM)
ax.set_aspect("equal")
ax.axis("off")
fig.savefig(out, facecolor="white")
print(out)
