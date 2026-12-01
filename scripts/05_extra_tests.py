# 05_extra_tests.py
# What it does: statistical tests on the held-out correlations from three_conditions.csv:
#   one-sample tests against zero, Friedman and repeated-measures ANOVA, pairwise
#   tests with Holm correction and exact sign flip, chi-square and binomial tests on
#   counts, and correlation between conditions. Draws the scatter plot of one
#   condition against another.
# Input:  $THESIS_BASE/three_conditions.csv (run 03_three_conditions.py first)
# Output: $THESIS_BASE/extra_tests_results.txt, $THESIS_BASE/fig42_scatter.png
# Thesis: Tables 4.9 to 4.13, Figure 4.2
# Written with the assistance of an AI tool (Claude, Anthropic); run, checked and used by the author.

import os
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests

BASE = os.environ.get("THESIS_BASE", os.path.expanduser("~/Desktop/data test"))
CSV = os.path.join(BASE, "three_conditions.csv")
COND = {"personal": "r_individual", "common": "r_common", "none": "r_lag0"}
NAMES = ["personal", "common", "none"]
PAIRS = [("personal", "none"), ("common", "none"), ("personal", "common")]

df = pd.read_csv(CSV)
pair = df.set_index(["subject", "signal"])[[COND[c] for c in NAMES]]
pair.columns = NAMES
part = pair.groupby(level="subject").mean()
assert len(pair) == 20 and len(part) == 10, "expected 10 participants x 2 signals"
out = []

def show(title, table):
    print("\n" + title)
    print(table.to_string())
    out.append((title, table))

# A one-sample tests against zero, participant means
rows = []
for c in NAMES:
    x = part[c].to_numpy()
    t = stats.ttest_1samp(x, 0.0)
    lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    w = stats.wilcoxon(x)
    rows.append([c, x.mean(), lo, hi, t.statistic, t.pvalue, w.pvalue])
A = pd.DataFrame(rows, columns=["condition", "mean", "ci_low", "ci_high", "t", "p_t", "p_wilcoxon"])
A["p_t_holm"] = multipletests(A["p_t"], method="holm")[1]
A["p_wilcoxon_holm"] = multipletests(A["p_wilcoxon"], method="holm")[1]
show("A. Mean held-out correlation against zero (10 participants, df = 9)", A.round(4))

# B omnibus tests
fr = stats.friedmanchisquare(*[part[c] for c in NAMES])
fr_pairs = stats.friedmanchisquare(*[pair[c] for c in NAMES])
ranks = stats.rankdata(-part[NAMES].to_numpy(), axis=1).mean(axis=0)
long_p = part.reset_index().melt(id_vars="subject", var_name="cond", value_name="r")
a1 = AnovaRM(long_p, "r", "subject", within=["cond"]).fit().anova_table
X = part[NAMES].to_numpy(); S = np.cov(X.T); k = 3
Sm = S.mean(); rm = S.mean(axis=1)
eps = (k ** 2 * (np.trace(S) / k - Sm) ** 2) / ((k - 1) * ((S ** 2).sum() - 2 * k * (rm ** 2).sum() + k ** 2 * Sm ** 2))
F1 = a1.loc["cond", "F Value"]
p_gg = stats.f.sf(F1, 2 * eps, 18 * eps)
long_pair = pair.reset_index().melt(id_vars=["subject", "signal"], var_name="cond", value_name="r")
a2 = AnovaRM(long_pair, "r", "subject", within=["signal", "cond"]).fit().anova_table
B = pd.DataFrame([
    ["Friedman, participants (n = 10)", fr.statistic, 2, "", fr.pvalue],
    ["Friedman, 20 pairs as blocks (not independent)", fr_pairs.statistic, 2, "", fr_pairs.pvalue],
    ["RM ANOVA, condition, participants", F1, "2, 18", "", a1.loc["cond", "Pr > F"]],
    ["RM ANOVA, condition, Greenhouse-Geisser", F1, "%.2f, %.2f" % (2 * eps, 18 * eps), "", p_gg],
    ["RM ANOVA 2 x 3, signal", a2.loc["signal", "F Value"], "1, 9", "", a2.loc["signal", "Pr > F"]],
    ["RM ANOVA 2 x 3, condition", a2.loc["cond", "F Value"], "2, 18", "", a2.loc["cond", "Pr > F"]],
    ["RM ANOVA 2 x 3, signal x condition", a2.loc["signal:cond", "F Value"], "2, 18", "", a2.loc["signal:cond", "Pr > F"]],
], columns=["test", "statistic", "df", "", "p"])
B = B.drop(columns=[""])
show("B. Tests across the three conditions", B.round(4))
print("Kendall W (Friedman, participants): %.3f" % (fr.statistic / (10 * 2)))
print("Mean ranks, 1 = highest correlation:", dict(zip(NAMES, ranks.round(2))))
print("Greenhouse-Geisser epsilon: %.3f" % eps)

# C pairwise tests, participant means
rows = []
for a, b in PAIRS:
    d = (part[a] - part[b]).to_numpy()
    t = stats.ttest_rel(part[a], part[b]); w = stats.wilcoxon(d)
    obs = abs(d.mean()); n = len(d)
    cnt = sum(1 for s in itertools.product([1, -1], repeat=n) if abs(np.mean(np.array(s) * d)) >= obs - 1e-15)
    rows.append([a + " minus " + b, d.mean(), t.statistic, t.pvalue, w.pvalue, cnt / 2 ** n])
C = pd.DataFrame(rows, columns=["comparison", "mean_diff", "t", "p_t", "p_wilcoxon", "p_signflip"])
C["p_t_holm"] = multipletests(C["p_t"], method="holm")[1]
C["p_wilcoxon_holm"] = multipletests(C["p_wilcoxon"], method="holm")[1]
show("C. Pairwise tests (10 participants, df = 9, exact sign flip over 1,024 patterns)", C.round(4))

# D chi-square and exact binomial on counts
rows = []
for a, b in PAIRS:
    kp = int((part[a] > part[b]).sum()); ch = stats.chisquare([kp, 10 - kp]); bt = stats.binomtest(kp, 10, 0.5)
    kq = int((pair[a] > pair[b]).sum()); cq = stats.chisquare([kq, 20 - kq]); bq = stats.binomtest(kq, 20, 0.5)
    rows.append([a + " > " + b, kp, ch.statistic, ch.pvalue, bt.pvalue, kq, cq.statistic, cq.pvalue, bq.pvalue])
D = pd.DataFrame(rows, columns=["comparison", "participants_higher_of_10", "chi2", "p_chi2", "p_exact",
                                "pairs_higher_of_20", "chi2_pairs", "p_chi2_pairs", "p_exact_pairs"])
show("D. Counts of higher values: chi-square (df = 1) and exact binomial test", D.round(4))

# E correlation between conditions
rows = []
for a, b in PAIRS:
    rp = stats.pearsonr(part[b], part[a]); sp = stats.spearmanr(part[b], part[a])
    rq = stats.pearsonr(pair[b], pair[a]); lr = stats.linregress(pair[b], pair[a])
    rows.append([a + " vs " + b, rp[0], rp[1], sp[0], sp[1], rq[0], rq[1], lr.slope, lr.intercept])
E = pd.DataFrame(rows, columns=["comparison", "r_participants", "p_r", "rho_participants", "p_rho",
                                "r_pairs", "p_r_pairs", "slope_pairs", "intercept_pairs"])
show("E. Correlation between conditions (participants n = 10, pairs n = 20)", E.round(4))

# F permutation p-values from Chapter 4 Table 4.3 are not recomputed here.

with open(os.path.join(BASE, "extra_tests_results.txt"), "w") as f:
    for title, tab in out:
        f.write(title + "\n" + tab.to_string() + "\n\n")
    f.write("Kendall W %.3f\nGG epsilon %.3f\nMean ranks %s\n" % (fr.statistic / 20, eps, dict(zip(NAMES, ranks.round(2)))))

# Figure 4.2: held-out correlation of one condition against another, with fitted line
panels = [("none", "personal", "Personal delay against no adjustment"),
          ("none", "common", "Common delay against no adjustment"),
          ("common", "personal", "Personal delay against common delay")]
lim = (min(pair.min()) - 0.01, max(pair.max()) + 0.01)
fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.7), dpi=300)
sig = pair.index.get_level_values("signal")
for ax, (xc, yc, title) in zip(axs, panels):
    for s, m, col in [("HR", "o", "#1F3864"), ("EDA", "^", "#C8811A")]:
        sel = sig == s
        ax.scatter(pair[xc][sel], pair[yc][sel], marker=m, s=14, color=col, label=s, zorder=3)
    ax.plot(lim, lim, linestyle=(0, (3, 3)), color="#9A9A9A", linewidth=0.8, zorder=1)
    lr = stats.linregress(pair[xc], pair[yc])
    xs = np.array(lim)
    ax.plot(xs, lr.intercept + lr.slope * xs, color="#B22222", linewidth=1.1, zorder=2)
    rq = stats.pearsonr(pair[xc], pair[yc])
    ax.set_title(title + "\nr = %.2f, p = %.3f" % (rq[0], rq[1]), fontsize=6.3)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.axhline(0, color="#CCCCCC", linewidth=0.5); ax.axvline(0, color="#CCCCCC", linewidth=0.5)
    ax.set_xlabel(xc.replace("none", "no adjustment").capitalize() + " (held-out r)", fontsize=6)
    ax.set_ylabel(yc.capitalize() + " (held-out r)", fontsize=6)
    ax.tick_params(labelsize=5.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].legend(fontsize=5.5, frameon=False, loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(BASE, "fig42_scatter.png"), facecolor="white")
print("\nSaved extra_tests_results.txt and fig42_scatter.png in", BASE)