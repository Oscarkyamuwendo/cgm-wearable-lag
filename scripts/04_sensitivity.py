# 04_sensitivity.py
# What it does: repeats the held-out test of 03_three_conditions.py for the baseline
#   and ten changed settings, one change at a time (detrend window, movement control,
#   folds, gap, lag range, HR and EDA limits), with bootstrap intervals (2000 draws). Seed 1.
# Input:  $THESIS_BASE/<subject>_pipeline_table.csv (10 participants)
# Output: $THESIS_BASE/sensitivity.csv
# Thesis: Table 4.8
# Written with the assistance of an AI tool (Claude, Anthropic); run, checked and used by the author.

import os
import numpy as np
import pandas as pd

BASE = os.environ.get("THESIS_BASE", os.path.expanduser("~/Desktop/data test"))
SUBJECTS = ["c1s01", "c1s02", "c1s03", "c1s04", "c1s05",
            "c2s01", "c2s02", "c2s03", "c2s04", "c2s05"]
SIGNALS = ["HR", "EDA"]
N_BOOT = 2000
SEED = 1

# one change at a time, compared with the baseline used in the main analysis
BASELINE = dict(window=36, movement=True, folds=4, gap=12, maxlag=12, hr_max=180, eda_max=100)
CONFIGS = [
    ("baseline", {}),
    ("detrend window 1 hour", dict(window=12)),
    ("detrend window 6 hours", dict(window=72)),
    ("no movement control", dict(movement=False)),
    ("3 folds", dict(folds=3)),
    ("5 folds", dict(folds=5)),
    ("gap 6 steps", dict(gap=6)),
    ("gap 24 steps", dict(gap=24)),
    ("lag range plus minus 30 min", dict(maxlag=6)),
    ("stricter HR limit 150", dict(hr_max=150)),
    ("stricter EDA limit 40", dict(eda_max=40)),
]

RAW = {}


def load(subject):
    if subject not in RAW:
        path = os.path.join(BASE, subject + "_pipeline_table.csv")
        RAW[subject] = pd.read_csv(path, parse_dates=["time"]) if os.path.exists(path) else None
    return RAW[subject]


def prepare(subject, cfg):
    t = load(subject).copy()
    t.loc[t["TEMP"] < 30, ["EDA", "TEMP", "HR"]] = np.nan
    t.loc[(t["EDA"] <= 0.05) | (t["EDA"] > cfg["eda_max"]), "EDA"] = np.nan
    t.loc[t["HR"] > cfg["hr_max"], "HR"] = np.nan
    grid = t.set_index("time")[["glucose", "EDA", "TEMP", "HR", "activity"]].resample("5min").mean()
    w = cfg["window"]
    resid = grid - grid.rolling(w, center=True, min_periods=max(4, w // 3)).mean()
    X = pd.concat([grid["activity"].shift(k) for k in [-2, -1, 0, 1, 2]], axis=1)

    def remove_activity(y):
        y = pd.Series(np.asarray(y), index=grid.index)
        if not cfg["movement"]:
            return y.to_numpy()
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


def fold_curves(g, s, ks, folds, gap):
    n = len(g)
    pos = np.where(~np.isnan(s))[0]
    if len(pos) < 400:
        return None
    out = []
    for chunk in np.array_split(pos, folds):
        lo, hi = chunk[0], chunk[-1]
        test = np.zeros(n, dtype=bool)
        test[lo:hi + 1] = True
        train = np.ones(n, dtype=bool)
        train[max(0, lo - gap):hi + gap + 1] = False
        out.append((np.array([corr_lag(g, s, k, train) for k in ks]),
                    np.array([corr_lag(g, s, k, test) for k in ks])))
    return out


def evaluate(curves, zero):
    rows = []
    for subj in curves:
        for sname in SIGNALS:
            mine = curves[subj].get(sname)
            if mine is None:
                continue
            ind, z0, com = [], [], []
            for f, (r_tr, r_te) in enumerate(mine):
                if np.all(np.isnan(r_tr)):
                    continue
                b = int(np.nanargmax(np.abs(r_tr)))
                others = [np.abs(curves[o][sname][f][0]) for o in curves
                          if o != subj and curves[o].get(sname) is not None and f < len(curves[o][sname])]
                if not others:
                    continue
                with np.errstate(all="ignore"):
                    mean_abs = np.nanmean(np.vstack(others), axis=0)
                if np.all(np.isnan(mean_abs)):
                    continue
                c = int(np.nanargmax(mean_abs))
                s_b = np.sign(r_tr[b])
                s_c = np.sign(r_tr[c]) if not np.isnan(r_tr[c]) else 1.0
                s_z = np.sign(r_tr[zero]) if not np.isnan(r_tr[zero]) else 1.0
                vals = (r_te[b] * s_b, r_te[zero] * s_z, r_te[c] * s_c)
                if any(np.isnan(v) for v in vals):
                    continue
                ind.append(vals[0]); z0.append(vals[1]); com.append(vals[2])
            if len(ind) < 2:
                continue
            rows.append({"subject": subj, "signal": sname, "r_individual": np.mean(ind),
                         "r_lag0": np.mean(z0), "r_common": np.mean(com)})
    return pd.DataFrame(rows)


def contrast(df, a, b, rng):
    d = (df[a] - df[b]).groupby(df["subject"]).mean().to_numpy()
    means = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(N_BOOT)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return d.mean(), lo, hi


def main():
    rng = np.random.default_rng(SEED)
    subjects = [s for s in SUBJECTS if load(s) is not None]
    out = []
    for name, change in CONFIGS:
        cfg = dict(BASELINE)
        cfg.update(change)
        ks = list(range(-cfg["maxlag"], cfg["maxlag"] + 1))
        zero = ks.index(0)
        curves = {}
        for s in subjects:
            g, sig = prepare(s, cfg)
            curves[s] = {n: fold_curves(g, sig[n], ks, cfg["folds"], cfg["gap"]) for n in SIGNALS}
        ev = evaluate(curves, zero)
        row = {"setting": name, "pairs": len(ev),
               "r_individual": ev.r_individual.mean(), "r_common": ev.r_common.mean(), "r_lag0": ev.r_lag0.mean()}
        for label, (a, b) in {"ind_minus_lag0": ("r_individual", "r_lag0"),
                              "common_minus_lag0": ("r_common", "r_lag0"),
                              "ind_minus_common": ("r_individual", "r_common")}.items():
            m, lo, hi = contrast(ev, a, b, rng)
            row[label] = m
            row[label + "_lo"] = lo
            row[label + "_hi"] = hi
            row[label + "_excludes_zero"] = bool(lo > 0 or hi < 0)
        out.append(row)
        print("done:", name)
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(BASE, "sensitivity.csv"), index=False)
    show = res[["setting", "pairs", "r_individual", "r_common", "r_lag0"]].round(3)
    print("")
    print(show.to_string(index=False))
    print("")
    for label in ["ind_minus_lag0", "common_minus_lag0", "ind_minus_common"]:
        print(label)
        t = res[["setting", label, label + "_lo", label + "_hi", label + "_excludes_zero"]].copy()
        t.columns = ["setting", "mean", "low", "high", "excludes_zero"]
        print(t.round(4).to_string(index=False))
        print("")


if __name__ == "__main__":
    main()