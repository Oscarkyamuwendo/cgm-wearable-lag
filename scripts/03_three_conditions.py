# 03_three_conditions.py
# What it does: held-out test of three conditions (personal lag, common lag, lag 0)
#   with 4 blocks and a 12-step gap between training and test parts; bootstrap
#   intervals over participants (5000 draws); and a check in which a known lag is
#   added to the real signals (4 effect sizes x 8 repetitions). Seed 1.
# Input:  $THESIS_BASE/<subject>_pipeline_table.csv (10 participants)
# Output: $THESIS_BASE/three_conditions.csv, $THESIS_BASE/recovery_check.csv,
#         differences with bootstrap intervals printed to the console
# Thesis: Table 4.4 (three_conditions.csv), Table 4.5 (console output),
#         Table 4.6 (lag columns of three_conditions.csv), Table 4.7 (recovery_check.csv)
# Written with the assistance of an AI tool (Claude, Anthropic); run, checked and used by the author.

import os
import numpy as np
import pandas as pd

BASE = os.environ.get("THESIS_BASE", os.path.expanduser("~/Desktop/data test"))
SUBJECTS = ["c1s01", "c1s02", "c1s03", "c1s04", "c1s05",
            "c2s01", "c2s02", "c2s03", "c2s04", "c2s05"]
SIGNALS = ["HR", "EDA"]
KS = list(range(-12, 13))   # lags from minus 60 to plus 60 minutes in 5 minute steps
GAP = 12                    # buffer of 12 steps between training and test blocks
FOLDS = 4
ZERO = KS.index(0)
N_BOOT = 5000
REPS = 8                    # repetitions of the recovery check per effect size
LEVELS = [0.05, 0.10, 0.20, 0.30]   # true correlation injected at the true lag
SEED = 1


def corr_lag(g, s, k, mask):
    # pairs glucose at step t with signal at step t plus k, only for t inside mask
    n = len(g)
    t = np.arange(0, n - k) if k >= 0 else np.arange(-k, n)
    t = t[mask[t]]
    a, b = g[t], s[t + k]
    ok = ~np.isnan(a) & ~np.isnan(b)
    if ok.sum() < 30:
        return np.nan
    return np.corrcoef(a[ok], b[ok])[0, 1]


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
    sig = {name: remove_activity(resid[name]) for name in SIGNALS}
    return g, sig


def fold_curves(g, s):
    # for each fold returns the correlation at every lag on the training part and on the test part
    n = len(g)
    pos = np.where(~np.isnan(s))[0]
    if len(pos) < 400:
        return None
    out = []
    for chunk in np.array_split(pos, FOLDS):
        lo, hi = chunk[0], chunk[-1]
        test = np.zeros(n, dtype=bool)
        test[lo:hi + 1] = True
        train = np.ones(n, dtype=bool)
        train[max(0, lo - GAP):hi + GAP + 1] = False
        r_tr = np.array([corr_lag(g, s, k, train) for k in KS])
        r_te = np.array([corr_lag(g, s, k, test) for k in KS])
        out.append((r_tr, r_te))
    return out


def evaluate(curves):
    # curves[subject][signal] is a list of (r_train, r_test) per fold, or None
    rows = []
    for subj in curves:
        for sname in SIGNALS:
            mine = curves[subj].get(sname)
            if mine is None:
                continue
            ind, zero, com, lags, clags = [], [], [], [], []
            for f, (r_tr, r_te) in enumerate(mine):
                if np.all(np.isnan(r_tr)):
                    continue
                # individual lag, chosen on this person's training part only
                b = int(np.nanargmax(np.abs(r_tr)))
                # common lag, chosen on the training parts of all the other participants
                others = []
                for other in curves:
                    if other == subj:
                        continue
                    oc = curves[other].get(sname)
                    if oc is not None and f < len(oc):
                        others.append(np.abs(oc[f][0]))
                if not others:
                    continue
                with np.errstate(all="ignore"):
                    mean_abs = np.nanmean(np.vstack(others), axis=0)
                if np.all(np.isnan(mean_abs)):
                    continue
                c = int(np.nanargmax(mean_abs))
                s_i = np.sign(r_tr[b])
                s_c = np.sign(r_tr[c]) if not np.isnan(r_tr[c]) else 1.0
                s_z = np.sign(r_tr[ZERO]) if not np.isnan(r_tr[ZERO]) else 1.0
                vals = (r_te[b] * s_i, r_te[ZERO] * s_z, r_te[c] * s_c)
                if any(np.isnan(v) for v in vals):
                    continue
                ind.append(vals[0]); zero.append(vals[1]); com.append(vals[2])
                lags.append(KS[b] * 5); clags.append(KS[c] * 5)
            if len(ind) < 3:
                continue
            rows.append({"subject": subj, "signal": sname,
                         "individual_lags_min": lags, "common_lags_min": clags,
                         "r_individual": float(np.mean(ind)),
                         "r_lag0": float(np.mean(zero)),
                         "r_common": float(np.mean(com))})
    return pd.DataFrame(rows)


def boot_ci(df, a, b, rng):
    # difference a minus b, averaged per participant, then bootstrap over participants
    d = (df[a] - df[b]).groupby(df["subject"]).mean()
    vals = d.to_numpy()
    means = [rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(N_BOOT)]
    return vals.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def inject(g, s_real, level, true_lag, rng):
    # synthetic signal: real noise plus glucose change shifted by a known lag
    z = s_real / np.nanstd(s_real)
    gz = g / np.nanstd(g)
    c = level / np.sqrt(1 - level ** 2)
    shifted = np.full(len(g), np.nan)
    if true_lag >= 0:
        shifted[true_lag:] = gz[:len(g) - true_lag]
    else:
        shifted[:len(g) + true_lag] = gz[-true_lag:]
    shifted = np.where(np.isnan(shifted), 0.0, shifted)
    return z + c * shifted


def main():
    rng = np.random.default_rng(SEED)
    data = {}
    for subj in SUBJECTS:
        if not os.path.exists(os.path.join(BASE, subj + "_pipeline_table.csv")):
            print(subj, "table missing, skipped")
            continue
        data[subj] = prepare(subj)

    curves = {s: {n: fold_curves(g, sig[n]) for n in SIGNALS} for s, (g, sig) in data.items()}
    real = evaluate(curves)
    real.to_csv(os.path.join(BASE, "three_conditions.csv"), index=False)
    print("REAL DATA, held out correlation per participant and signal")
    print(real[["subject", "signal", "r_individual", "r_common", "r_lag0"]].round(3).to_string(index=False))
    print("")
    for a, b in [("r_individual", "r_lag0"), ("r_common", "r_lag0"), ("r_individual", "r_common")]:
        m, lo, hi = boot_ci(real, a, b, rng)
        print(a, "minus", b, ": mean", round(m, 4), "95 percent bootstrap interval", round(lo, 4), "to", round(hi, 4))
    print("Mean held out r: individual", round(real.r_individual.mean(), 3),
          "common", round(real.r_common.mean(), 3), "lag 0", round(real.r_lag0.mean(), 3))

    print("")
    print("RECOVERY CHECK, known lag injected into the real noise")
    rec_rows = []
    for level in LEVELS:
        for rep in range(REPS):
            syn_curves = {}
            truth = {}
            for subj, (g, sig) in data.items():
                syn_curves[subj] = {}
                for n in SIGNALS:
                    if np.all(np.isnan(sig[n])):
                        syn_curves[subj][n] = None
                        continue
                    L = int(rng.integers(-6, 9))   # true lag of minus 30 to plus 40 minutes
                    truth[(subj, n)] = L * 5
                    syn_curves[subj][n] = fold_curves(g, inject(g, sig[n], level, L, rng))
            ev = evaluate(syn_curves)
            if ev.empty:
                continue
            hit = []
            for _, r in ev.iterrows():
                tl = truth[(r["subject"], r["signal"])]
                hit.append(np.mean([abs(x - tl) <= 5 for x in r["individual_lags_min"]]))
            rec_rows.append({"level": level, "rep": rep,
                             "lag_recovered": float(np.mean(hit)),
                             "r_individual": ev.r_individual.mean(),
                             "r_common": ev.r_common.mean(),
                             "r_lag0": ev.r_lag0.mean()})
    rec = pd.DataFrame(rec_rows)
    rec.to_csv(os.path.join(BASE, "recovery_check.csv"), index=False)
    summary = rec.groupby("level")[["lag_recovered", "r_individual", "r_common", "r_lag0"]].mean().round(3)
    print(summary.to_string())
    print("lag_recovered is the share of chosen lags within 5 minutes of the true lag")


if __name__ == "__main__":
    main()