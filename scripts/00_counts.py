# 00_counts.py
# What it does: counts, per participant, the five-minute steps with data after the
#   cleaning rules (glucose, EDA, TEMP, HR, movement), the days these cover (steps / 288),
#   the steps with glucose below 70 mg/dL, and the steps usable for HR and EDA (glucose
#   change and signal both present after detrending and movement control). It also
#   repeats the random draws of the permutation test in 01_prepare_and_permutation.py
#   (seed 0, HR then EDA, shifts of 72 to 864 steps, at least 70 percent overlap,
#   300 accepted draws) to count the tries. Prints the result next to the values
#   reported in the thesis.
#   The clock offset of Table 4.1 cannot be computed from the pipeline tables; it is
#   printed by 01_prepare_and_permutation.py.
# Input:  $THESIS_BASE/<subject>_pipeline_table.csv (10 participants)
# Output: $THESIS_BASE/counts.csv; comparison with the thesis printed to the console
# Thesis: Table 4.1 (except clock offset), Table 4.2
# Written with the assistance of an AI tool (Claude, Anthropic); run, checked and used by the author.

import os
import importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("three_conditions", os.path.join(HERE, "03_three_conditions.py"))
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)

BASE = tc.BASE
SUBJECTS = tc.SUBJECTS
KS = list(range(-12, 13))

# Values as printed in the thesis (Table 4.1 and Table 4.2)
THESIS = pd.DataFrame([
    # subject, offset, glucose_days, eda_days, hr_days, below70, glucose, eda, temp, hr, movement, tries_hr, tries_eda
    ["c1s01", 5, 87.5, 10.0, 10.2, 1330, 25187, 2871, 2939, 2944, 2964, 11668, 8893],
    ["c1s02", 5, 73.4, 16.0, 16.0, 225, 21138, 4621, 4614, 4619, 4864, 300, 300],
    ["c1s03", 5, 87.8, 7.7, 10.9, 537, 25295, 2225, 3144, 3145, 3275, 488, 615],
    ["c1s04", 5, 16.1, 12.0, 12.0, 10, 4634, 3461, 3459, 3461, 3534, 1382, 1272],
    ["c1s05", 5, 87.7, 12.8, 12.9, 1433, 25248, 3699, 3706, 3708, 3759, 539, 516],
    ["c2s01", 5, 86.6, 14.2, 14.2, 825, 24951, 4098, 4099, 4102, 4178, 1712, 1530],
    ["c2s02", 5, 88.8, 12.4, 12.6, 2843, 25580, 3581, 3620, 3626, 3801, 775, 837],
    ["c2s03", 5, 84.0, 10.4, 10.4, 893, 24192, 2996, 2997, 2998, 3040, 4387, 4245],
    ["c2s04", 5, 88.3, 13.1, 13.1, 683, 25431, 3762, 3756, 3761, 3808, 958, 997],
    ["c2s05", 6, 86.1, 11.5, 12.4, 1093, 24807, 3316, 3561, 3565, 3728, 455, 420],
], columns=["subject", "offset_h", "glucose_days", "eda_days", "hr_days", "below70",
            "glucose_steps", "eda_steps", "temp_steps", "hr_steps", "movement_steps",
            "tries_hr", "tries_eda"]).set_index("subject")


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


def grid_counts(subject):
    # same cleaning and 5-minute grid as prepare() in 03_three_conditions.py
    t = pd.read_csv(os.path.join(BASE, subject + "_pipeline_table.csv"), parse_dates=["time"])
    t.loc[t["TEMP"] < 30, ["EDA", "TEMP", "HR"]] = np.nan
    t.loc[(t["EDA"] <= 0.05) | (t["EDA"] > 100), "EDA"] = np.nan
    t.loc[t["HR"] > 180, "HR"] = np.nan
    grid = t.set_index("time")[["glucose", "EDA", "TEMP", "HR", "activity"]].resample("5min").mean()
    n = {c: int(grid[c].notna().sum()) for c in ["glucose", "EDA", "TEMP", "HR", "activity"]}
    return {"glucose_days": round(n["glucose"] / 288, 1), "eda_days": round(n["EDA"] / 288, 1),
            "hr_days": round(n["HR"] / 288, 1), "below70": int((grid["glucose"] < 70).sum()),
            "glucose_steps": n["glucose"], "eda_steps": n["EDA"], "temp_steps": n["TEMP"],
            "hr_steps": n["HR"], "movement_steps": n["activity"]}


def tries(g, s, rng):
    # the draw loop of the permutation test in 01_prepare_and_permutation.py, counting tries only
    n_obs = int((~np.isnan(g) & ~np.isnan(s)).sum())
    accepted, count = 0, 0
    while accepted < 300 and count < 20000:
        count += 1
        rolled = np.roll(s, int(rng.integers(72, 864)))
        if int((~np.isnan(g) & ~np.isnan(rolled)).sum()) < 0.7 * n_obs:
            continue
        if np.all(np.isnan(np.array([corr_at(g, rolled, k) for k in KS]))):
            continue
        accepted += 1
    return n_obs, count


def main():
    rows = []
    for subj in SUBJECTS:
        row = {"subject": subj}
        row.update(grid_counts(subj))
        g, sig = tc.prepare(subj)
        rng = np.random.default_rng(0)
        for name in ["HR", "EDA"]:
            row["usable_" + name.lower()], row["tries_" + name.lower()] = tries(g, sig[name], rng)
        rows.append(row)
        print("done", subj)
    res = pd.DataFrame(rows).set_index("subject")
    res.to_csv(os.path.join(BASE, "counts.csv"))

    cols = [c for c in THESIS.columns if c in res.columns]
    print("\nComputed (left) and thesis (right); * marks a difference")
    show = pd.DataFrame(index=res.index)
    for c in cols:
        show[c] = [("%s | %s" % (a, b)) + ("" if a == b else " *") for a, b in zip(res[c], THESIS[c])]
    print(show.T.to_string())
    print("\nSteps usable for the correlation (glucose change and signal both present after detrending and movement control):")
    print(res[["usable_hr", "usable_eda"]].T.to_string())
    print("\nCells that differ from the thesis:", int(sum((res[c] != THESIS[c]).sum() for c in cols)), "of", len(cols) * len(res))


if __name__ == "__main__":
    main()
