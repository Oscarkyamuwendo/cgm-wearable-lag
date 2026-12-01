# 01_prepare_and_permutation.py
# Recovered from VS Code local history: the version of "import pickle.py" saved on
#   29 Oct 03:07, which wrote the *_pipeline_table.csv files (03:09-03:26) and
#   pipeline_results.csv (03:26) used in the thesis.
# What it does: downloads the needed PhysioCGM files from figshare (article 28136294;
#   only cgm.csv, the E4 EDA/TEMP/HR/ACC files and 25 .pkl clips are fetched). Detects the
#   clock offset between the E4 and the CGM file by matching EDA to the processed clips
#   (5 h for 9 participants, 6 h for c2s05). Builds one row per CGM reading with the
#   wearable mean of the 5 minutes before it (at least 3 of 5 minutes), activity = SD of
#   ACC magnitude. Then cleans, detrends and removes movement, computes lag curves for
#   -12..+12 steps and a permutation test: circular shifts of 72 to 864 steps, a draw is
#   accepted if at least 70 percent of steps still overlap, 300 accepted draws,
#   p = (count + 1) / 301. Seed 0 per participant.
# Input:  network access to figshare (requests, remotezip)
# Output: $THESIS_BASE/<subject>_pipeline_table.csv, $THESIS_BASE/pipeline_results.csv;
#         offsets, step counts and permutation tries printed to the console
#         (a temporary folder $THESIS_BASE/<subject>_work is created and deleted)
# Thesis: Table 4.3; clock offset column of Table 4.1; tries columns of Table 4.2
# Written with the assistance of an AI tool (Claude, Anthropic); run, checked and used by the author.

import os
import glob
import pickle
import shutil
import numpy as np
import pandas as pd
import requests
from remotezip import RemoteZip

ARTICLE_ID = 28136294
BASE = os.environ.get("THESIS_BASE", os.path.expanduser("~/Desktop/data test"))
SUBJECTS = ["c1s01", "c1s02", "c1s03", "c1s04", "c1s05",
            "c2s01", "c2s02", "c2s03", "c2s04", "c2s05"]
SIGNAL_FILES = ("eda.csv", "temp.csv", "hr.csv", "acc.csv")
TIME_COL = "Timestamp (YYYY-MM-DDThh:mm:ss)"


def get_urls():
    r = requests.get("https://api.figshare.com/v2/articles/%d/files" % ARTICLE_ID,
                     params={"page_size": 100}, timeout=60)
    return {f["name"]: f["download_url"] for f in r.json()}


def read_e4(path, offset):
    # first line is the UTC start time, second line the sample rate
    try:
        with open(path) as f:
            start = float(f.readline().split(",")[0])
            rate = float(f.readline().split(",")[0])
        data = pd.read_csv(path, skiprows=2, header=None).to_numpy(dtype=float)
    except Exception:
        return None
    if len(data) < 100:
        return None
    t0 = pd.to_datetime(start, unit="s") - pd.Timedelta(hours=offset)
    index = t0 + pd.to_timedelta(np.arange(len(data)) / rate, unit="s")
    return data, index


def fetch(subject, urls, work):
    with RemoteZip(urls[subject + "_raw.zip"]) as z:
        for n in z.namelist():
            p = n.replace("\\", "/")
            if p.endswith("/"):
                continue
            base = os.path.basename(p).lower()
            if base == "cgm.csv" or (p.startswith("e4/") and base in SIGNAL_FILES):
                z.extract(n, work)


def detect_offset(subject, urls, work):
    clips = []
    with RemoteZip(urls[subject + "_processed.zip"]) as z:
        pkls = [n for n in z.namelist() if n.lower().endswith(".pkl")]
        picks = [pkls[i] for i in np.linspace(0, len(pkls) - 1, 25).astype(int)]
        for n in picks:
            with z.open(n) as f:
                obj = pickle.load(f)
            eda = obj["e4"].get("EDA")
            if eda is not None and len(eda["EDA"]) > 100:
                clips.append(obj)
    series_list = []
    for path in glob.glob(os.path.join(work, "e4", "*", "EDA.csv")):
        res = read_e4(path, 0)
        if res is not None:
            data, index = res
            series_list.append(pd.Series(data[:, 0], index=index))
    for obj in clips[:5]:
        t = pd.to_datetime(np.asarray(obj["e4"]["EDA"]["Time"]))
        target = np.asarray(obj["e4"]["EDA"]["EDA"], dtype=float)
        for series in series_list:
            for offset in range(-3, 11):
                w = series[t.min() + pd.Timedelta(hours=offset): t.max() + pd.Timedelta(hours=offset)]
                if len(w) == len(target) and abs(w.mean() - target.mean()) < 1e-6:
                    return offset
    return None


def minute_series(work, name, offset, how):
    pieces = []
    for path in glob.glob(os.path.join(work, "e4", "*", name + ".csv")):
        res = read_e4(path, offset)
        if res is None:
            continue
        data, index = res
        if name == "ACC":
            values = np.sqrt((data[:, :3] ** 2).sum(axis=1))
        else:
            values = data[:, 0]
        s = pd.Series(values, index=index)
        pieces.append(s.resample("1min").std() if how == "std" else s.resample("1min").mean())
    s = pd.concat(pieces)
    return s.groupby(level=0).mean().sort_index()


def build_table(work, offset):
    cgm = pd.read_csv(os.path.join(work, "cgm.csv"))
    cgm = cgm[cgm["Event Type"] == "EGV"].copy()
    cgm["time"] = pd.to_datetime(cgm[TIME_COL])
    cgm["glucose"] = pd.to_numeric(cgm["Glucose Value (mg/dL)"], errors="coerce")
    table = cgm[["Index", "time", "glucose"]].dropna().reset_index(drop=True)
    keys = table["time"].dt.floor("1min")
    for name, col, how in [("EDA", "EDA", "mean"), ("TEMP", "TEMP", "mean"),
                           ("HR", "HR", "mean"), ("ACC", "activity", "std")]:
        s = minute_series(work, name, offset, how)
        window = s.asfreq("1min").rolling(5, min_periods=3).mean()
        table[col] = window.reindex(keys).to_numpy()
    return table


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


def analyze(subject, table):
    t = table.copy()
    t.loc[t["TEMP"] < 30, ["EDA", "TEMP", "HR"]] = np.nan
    t.loc[(t["EDA"] <= 0.05) | (t["EDA"] > 100), "EDA"] = np.nan
    t.loc[t["HR"] > 180, "HR"] = np.nan
    grid = t.set_index("time")[["glucose", "EDA", "TEMP", "HR", "activity"]].resample("5min").mean()
    resid = grid - grid.rolling(36, center=True, min_periods=12).mean()

    print("  glucose points:", int(grid["glucose"].notna().sum()),
          " about", round(grid["glucose"].notna().sum() / 288, 1), "full days")
    print("  points below 70:", int((grid["glucose"] < 70).sum()))
    for name in ["EDA", "TEMP", "HR", "activity"]:
        print("  non missing", name, int(grid[name].notna().sum()))

    X = pd.concat([grid["activity"].shift(k) for k in [-2, -1, 0, 1, 2]], axis=1)

    def remove_activity(y):
        y = pd.Series(np.asarray(y), index=grid.index)
        mask = y.notna() & X.notna().all(axis=1)
        if mask.sum() < 100:
            return np.full(len(y), np.nan)
        A = np.column_stack([np.ones(mask.sum()), X[mask].to_numpy()])
        beta, *_ = np.linalg.lstsq(A, y[mask].to_numpy(), rcond=None)
        out = pd.Series(np.nan, index=grid.index)
        out[mask] = y[mask].to_numpy() - A @ beta
        return out.to_numpy()

    g_ctrl = remove_activity(grid["glucose"].diff())
    rng = np.random.default_rng(0)
    rows = []
    for sname in ["HR", "EDA"]:
        s_ctrl = remove_activity(resid[sname])
        ks = list(range(-12, 13))
        curve = np.array([corr_at(g_ctrl, s_ctrl, k) for k in ks])
        if np.all(np.isnan(curve)):
            continue
        best = int(np.nanargmax(np.abs(curve)))
        obs = abs(curve[best])

        n_obs = int((~np.isnan(g_ctrl) & ~np.isnan(s_ctrl)).sum())
        null = []
        tries = 0
        while len(null) < 300 and tries < 20000:
            tries += 1
            shift = int(rng.integers(72, 864))
            rolled = np.roll(s_ctrl, shift)
            n_pair = int((~np.isnan(g_ctrl) & ~np.isnan(rolled)).sum())
            if n_pair < 0.7 * n_obs:
                continue
            c = np.array([corr_at(g_ctrl, rolled, k) for k in ks])
            if np.all(np.isnan(c)):
                continue
            null.append(np.nanmax(np.abs(c)))
        if len(null) < 100:
            p = float("nan")
        else:
            p = (np.sum(np.array(null) >= obs) + 1) / (len(null) + 1)
        print("  ", subject, sname, "null draws accepted:", len(null), "after", tries, "tries")

        rows.append({"subject": subject, "signal": sname,
                     "best_lag_min": ks[best] * 5, "r_at_best": round(curve[best], 3),
                     "r_at_lag0": round(curve[ks.index(0)], 3), "p_perm": round(p, 3)})
    return rows


urls = get_urls()
results = []
for subject in SUBJECTS:
    print("")
    print("Subject:", subject)
    work = os.path.join(BASE, subject + "_work")
    os.makedirs(work, exist_ok=True)
    fetch(subject, urls, work)
    offset = detect_offset(subject, urls, work)
    print("  detected offset (hours):", offset)
    if offset is None:
        print("  no offset found, skipping this subject")
        shutil.rmtree(work, ignore_errors=True)
        continue
    table = build_table(work, offset)
    table.to_csv(os.path.join(BASE, subject + "_pipeline_table.csv"), index=False)
    results.extend(analyze(subject, table))
    shutil.rmtree(work, ignore_errors=True)

out = pd.DataFrame(results)
out.to_csv(os.path.join(BASE, "pipeline_results.csv"), index=False)
print("")
print(out.to_string(index=False))