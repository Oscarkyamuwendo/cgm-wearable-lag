# 02_lag_curves.py
# What it does: cleans each participant's 5-minute table, removes slow trends
#   (3-hour centred rolling mean) and movement, and computes the correlation between
#   glucose change and HR / EDA at lags of -12..+12 steps (-60..+60 min). Draws the
#   95 percent band of 200 circularly shifted (shuffled) signals per participant.
#   If h2_results.csv is present it also draws a bar chart of individual lag minus lag 0.
# Input:  $THESIS_BASE/<subject>_pipeline_table.csv (10 participants)
#         $THESIS_BASE/h2_results.csv (optional, older held-out result)
# Output: $THESIS_BASE/figure1_lag_curves.png
#         $THESIS_BASE/figure2_h2_differences.png (only if h2_results.csv exists; not used in the thesis)
# Thesis: Figure 4.1
# Written with the assistance of an AI tool (Claude, Anthropic); run, checked and used by the author.

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.environ.get("THESIS_BASE", os.path.expanduser("~/Desktop/data test"))
SUBJECTS = ["c1s01", "c1s02", "c1s03", "c1s04", "c1s05",
            "c2s01", "c2s02", "c2s03", "c2s04", "c2s05"]
KS = list(range(-12, 13))
N_SHUFFLES = 200


def corr_np(a, b):
    m = ~np.isnan(a) & ~np.isnan(b)
    if m.sum() < 30:
        return np.nan
    return np.corrcoef(a[m], b[m])[0, 1]


def corr_at(g, s, k):
    if k > 0:
        return corr_np(g[:-k], s[k:])
    if k < 0:
        return corr_np(g[-k:], s[:k])
    return corr_np(g, s)


def prepare(subject):
    t = pd.read_csv(os.path.join(BASE, subject + "_pipeline_table.csv"), parse_dates=["time"])
    t.loc[t["TEMP"] < 30, ["EDA", "TEMP", "HR"]] = np.nan
    t.loc[(t["EDA"] <= 0.05) | (t["EDA"] > 100), "EDA"] = np.nan
    t.loc[t["HR"] > 180, "HR"] = np.nan
    grid = t.set_index("time")[["glucose", "EDA", "TEMP", "HR", "activity"]].resample("5min").mean()
    resid = grid - grid.rolling(36, center=True, min_periods=12).mean()
    X = pd.concat([grid["activity"].shift(k) for k in [-2, -1, 0, 1, 2]], axis=1)

    def remove_activity(y):
        y = pd.Series(np.asarray(y), index=grid.index)
        m = y.notna() & X.notna().all(axis=1)
        if m.sum() < 100:
            return np.full(len(y), np.nan)
        A = np.column_stack([np.ones(m.sum()), X[m].to_numpy()])
        beta, *_ = np.linalg.lstsq(A, y[m].to_numpy(), rcond=None)
        out = pd.Series(np.nan, index=grid.index)
        out[m] = y[m].to_numpy() - A @ beta
        return out.to_numpy()

    g = remove_activity(grid["glucose"].diff())
    return resid, g, remove_activity


rng = np.random.default_rng(1)
lag_minutes = [k * 5 for k in KS]
fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharey=True)
colors = {"HR": "tab:blue", "EDA": "tab:orange"}

for ax, subject in zip(axes.ravel(), SUBJECTS):
    path = os.path.join(BASE, subject + "_pipeline_table.csv")
    if not os.path.exists(path):
        ax.set_title(subject + " missing")
        continue
    resid, g, remove_activity = prepare(subject)
    for sname in ["HR", "EDA"]:
        s = remove_activity(resid[sname])
        curve = np.array([corr_at(g, s, k) for k in KS])
        n_obs = int((~np.isnan(g) & ~np.isnan(s)).sum())
        shuffled = []
        tries = 0
        while len(shuffled) < N_SHUFFLES and tries < 10000:
            tries += 1
            rolled = np.roll(s, int(rng.integers(72, 864)))
            if int((~np.isnan(g) & ~np.isnan(rolled)).sum()) < 0.7 * n_obs:
                continue
            shuffled.append([corr_at(g, rolled, k) for k in KS])
        if len(shuffled) >= 50:
            low, high = np.nanpercentile(np.array(shuffled), [2.5, 97.5], axis=0)
            ax.fill_between(lag_minutes, low, high, color=colors[sname], alpha=0.15)
        ax.plot(lag_minutes, curve, color=colors[sname], label=sname)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axvline(0, color="grey", linewidth=0.6, linestyle=":")
    ax.set_title(subject)
    ax.set_xlabel("lag in minutes (positive: signal after glucose)")
    print("done", subject)

axes[0, 0].set_ylabel("correlation with glucose change")
axes[1, 0].set_ylabel("correlation with glucose change")
axes[0, 0].legend(loc="upper left")
fig.suptitle("Correlation of wearable signals with glucose change by lag, after movement control. "
             "Shaded bands: range of shuffled signals (95 percent).")
fig.tight_layout()
fig.savefig(os.path.join(BASE, "figure1_lag_curves.png"), dpi=150)

# Figure 2: individual lag against lag 0 on held out data
h2_path = os.path.join(BASE, "h2_results.csv")
if os.path.exists(h2_path):
    h2 = pd.read_csv(h2_path)
    labels = [a + " " + b for a, b in zip(h2["subject"], h2["signal"])]
    fig2, ax2 = plt.subplots(figsize=(12, 5))
    bar_colors = ["tab:green" if d > 0 else "tab:red" for d in h2["difference"]]
    ax2.bar(range(len(h2)), h2["difference"], color=bar_colors)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(range(len(h2)))
    ax2.set_xticklabels(labels, rotation=70, ha="right")
    ax2.set_ylabel("held out r: individual lag minus lag 0")
    ax2.set_title("Does an individually chosen lag beat lag 0 on new data? Green: yes, red: no")
    fig2.tight_layout()
    fig2.savefig(os.path.join(BASE, "figure2_h2_differences.png"), dpi=150)

print("Saved figures in", BASE)