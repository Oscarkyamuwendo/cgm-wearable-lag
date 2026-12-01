# 06_fig43.py
# What it does: bar chart of the differences in held-out correlation between the three
#   conditions for each participant and signal, in three panels: personal delay minus
#   no adjustment, common delay minus no adjustment, personal delay minus common delay.
#   Dark blue bars are positive differences, light blue bars negative.
# Input:  $THESIS_BASE/three_conditions.csv (run 03_three_conditions.py first)
# Output: $THESIS_BASE/fig43_differences.png (300 dpi)
# Thesis: Figure 4.3
# Written with the assistance of an AI tool (Claude, Anthropic); run, checked and used by the author.

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.environ.get("THESIS_BASE", os.path.expanduser("~/Desktop/data test"))
POS, NEG = "#1F3864", "#9DB0CF"
PANELS = [("r_individual", "r_lag0", "Personal delay minus no adjustment"),
          ("r_common", "r_lag0", "Common delay minus no adjustment"),
          ("r_individual", "r_common", "Personal delay minus common delay")]

df = pd.read_csv(os.path.join(BASE, "three_conditions.csv"))
labels = df["subject"] + " " + df["signal"]
x = np.arange(len(df))
diffs = [(df[a] - df[b]).to_numpy() for a, b, _ in PANELS]
lim = max(np.abs(d).max() for d in diffs) * 1.1

fig, axs = plt.subplots(3, 1, figsize=(6.8, 7.6), sharex=True, sharey=True)
for ax, d, (_, _, title) in zip(axs, diffs, PANELS):
    ax.bar(x, d, width=0.7, color=[POS if v > 0 else NEG for v in d], zorder=2)
    ax.axhline(0, color="#333333", linewidth=0.8, zorder=3)
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_ylabel("Difference in r", fontsize=8)
    ax.set_ylim(-lim, lim)
    ax.tick_params(labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[-1].set_xticks(x)
axs[-1].set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(BASE, "fig43_differences.png"), dpi=300, facecolor="white")
print("Saved fig43_differences.png in", BASE)
