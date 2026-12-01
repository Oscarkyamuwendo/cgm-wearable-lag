# Person-specific time delay between wearable signals and glucose sensor readings

Analysis code for the bachelor thesis *Effect of Person-Specific Time Delay Adjustment on Matching Wearable Signals with Glucose Sensor Readings*.

## Summary

The study uses the PhysioCGM data of 10 people with type 1 diabetes. Heart rate (HR) and electrodermal activity (EDA) from an Empatica E4 wristband were matched to Dexcom continuous glucose monitor (CGM) readings on a 5-minute grid. The target is the change in glucose between two readings. Slow trends and movement were removed from all signals. The analysis then compares three ways of aligning a wearable signal with glucose change in a held-out test: a lag chosen separately for each person (personal delay), one lag chosen on the other participants (common delay), and no lag (lag 0). Lags from -60 to +60 minutes were considered. The scripts also run a check in which a known lag is added to the real signals, a sensitivity analysis over ten changed settings, and further statistical tests on the held-out results.

## Data

The data are not included in this repository. The PhysioCGM dataset has its own licence and must be obtained from its source:

> Quamer et al. (2025). PhysioCGM. *Scientific Data*. https://doi.org/10.1038/s41597-025-06090-6

The scripts in this repository start from one prepared table per participant, named `<subject>_pipeline_table.csv`, for the subjects `c1s01` to `c1s05` and `c2s01` to `c2s05`. Each table has the columns `time, glucose, EDA, TEMP, HR, activity`. It holds one row per CGM reading. The wearable values are the mean of the 5 minutes before each reading, kept only when at least 3 of the 5 minutes had data. The E4 clock was shifted by UTC-5 to match the CGM file (UTC-6 for c2s05).

**The preparation script that builds these tables from the raw PhysioCGM files is not included in this version.**

Put the ten tables in one folder outside the repository, or in a `data/` folder inside it (`data/` is ignored by git), for example:

```
cgm-wearable-lag/
  data/
    c1s01_pipeline_table.csv
    ...
    c2s05_pipeline_table.csv
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code was run with Python 3.15.0 and the package versions in `requirements.txt`.

Set `THESIS_BASE` to the folder that holds the tables:

```bash
export THESIS_BASE="$PWD/data"
```

All scripts read their input from `THESIS_BASE` and write their output files into the same folder. If `THESIS_BASE` is not set, the scripts fall back to `~/Desktop/data test`, the folder used for the thesis.

## Run order

```bash
./run_all.sh
```

or one by one:

```bash
python scripts/02_lag_curves.py
python scripts/03_three_conditions.py
python scripts/04_sensitivity.py
python scripts/05_extra_tests.py      # needs three_conditions.csv from step 03
```

The full chain takes about two minutes on a laptop. All random steps use fixed seeds, so the output is the same on every run.

## Scripts, outputs and thesis tables

| Script | Output files | Thesis |
|---|---|---|
| `scripts/02_lag_curves.py` | `figure1_lag_curves.png` (and `figure2_h2_differences.png` if `h2_results.csv` is present; not used in the thesis) | Figure 4.1 |
| `scripts/03_three_conditions.py` | `three_conditions.csv`, `recovery_check.csv`, interval results printed to the console | Tables 4.4, 4.5, 4.6, 4.7 |
| `scripts/04_sensitivity.py` | `sensitivity.csv` | Table 4.8 |
| `scripts/05_extra_tests.py` | `extra_tests_results.txt`, `fig42_scatter.png` | Tables 4.9 to 4.13, Figure 4.2 |

The script numbering starts at 02 because step 01 (preparation) is not included.

The `results/` folder holds the output files used in the thesis. It also has `pipeline_results.csv` (the values of Table 4.3) and `h2_results.csv` (an earlier held-out result). The scripts that made these two files are not included.

## Not included in this version

- Preparation of `<subject>_pipeline_table.csv` from the raw PhysioCGM files.
- Table 4.1 (data available per participant) and Table 4.2 (steps with data and permutation tries).
- Table 4.3 (best lag and permutation p-value, 300 accepted shifts). The values are in `results/pipeline_results.csv`.
- Figure 4.3 (differences between the conditions for each participant and signal).

## Note on authorship

The scripts were written with the assistance of an AI tool (Claude, Anthropic). The author ran and checked them and used them for the thesis.
