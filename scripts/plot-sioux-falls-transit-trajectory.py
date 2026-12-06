"""Plot one saved regional search of the line-based instance; nothing is rerun.

Usage: python scripts/plot-sioux-falls-transit-trajectory.py RESULT.json OUT.pdf
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run = json.loads(Path(sys.argv[1]).read_text())
history, attempts = run["candidate_region_history"], run["nlp_attempts"]
assert run["valid"] and run["diagnostics"]["full_separation"]
initial, final, offset = [], [], 0
for row in history:
    rounds = row["generation_iterations"]
    counts = [attempt["critical_constraints"] for attempt in attempts[offset : offset + rounds]]
    initial.append(counts[0])
    final.append(counts[-1])
    offset += rounds
assert offset == len(attempts)
profits = [run["initial_profit"]] + [row["true_profit"] for row in history]
assert np.all(np.diff(profits) >= -1e-7)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "pdf.fonttype": 42,
})
blue, orange = "#28638F", "#C97B32"
regions = np.arange(1, len(history) + 1)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.5), layout="constrained")
ax = axes[0]
ax.plot(np.arange(len(profits)), profits, "o-", color=blue, ms=3, lw=1.4)
ax.set(xlabel="Regional solve (0 = initial menu)", ylabel="Profit (USD/traveler/month)",
       title="(a) Profit", xticks=np.arange(0, len(profits), 2), xlim=(-0.6, len(history) + 0.6))
ax.set_ylim(0, max(profits) * 1.15)
ax.annotate(f"Initial: {profits[0]:.2f}", (0, profits[0]), xytext=(7, -3),
            textcoords="offset points", fontsize=8)
ax.annotate(f"Final: {profits[-1]:.2f}", (len(history), profits[-1]), xytext=(0, 6),
            textcoords="offset points", ha="right", fontsize=8)
ax.grid(axis="y", alpha=0.2)
ax = axes[1]
ax.bar(regions, initial, color=blue, width=0.72, label="Initial constraints")
ax.bar(regions, np.subtract(final, initial), bottom=initial, color=orange, width=0.72,
       label="Added by constraint generation")
ax.set(xlabel="Region visited", ylabel="Choice constraints", title="(b) Constraints per region",
       xticks=regions[1::2], ylim=(0, max(final) * 1.3))
ax.legend(frameon=False, fontsize=8, loc="upper left", ncols=2)
ax.grid(axis="y", alpha=0.2)
fig.savefig(sys.argv[2])
if len(sys.argv) > 3:
    fig.savefig(sys.argv[3], dpi=110)
print(len(history), profits[0], profits[-1], min(initial), max(initial), min(final), max(final))
