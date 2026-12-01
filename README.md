# Person-specific time delay between wearable signals and glucose sensor readings

Analysis code for the bachelor thesis *Effect of Person-Specific Time Delay Adjustment on Matching Wearable Signals with Glucose Sensor Readings*.

## Summary

The study uses the PhysioCGM data of 10 people with type 1 diabetes. Heart rate (HR) and electrodermal activity (EDA) from an Empatica E4 wristband were matched to Dexcom continuous glucose monitor (CGM) readings on a 5-minute grid. The target is the change in glucose between two readings. Slow trends and movement were removed from all signals. The analysis then compares three ways of aligning a wearable signal with glucose change in a held-out test: a lag chosen separately for each person (personal delay), one lag chosen on the other participants (common delay), and no lag (lag 0). Lags from -60 to +60 minutes were considered. The scripts also run a permutation test on the lag curves, a check in which a known lag is added to the real signals, a sensitivity analysis over ten changed settings, and further statistical tests on the held-out results.

## Data

The data are not included in this repository. The PhysioCGM dataset has its own licence:

> Quamer et al. (2025). PhysioCGM. *Scientific Data*. https://doi.org/10.1038/s41597-025-06090-6

`scripts/01_prepare_and_permutation.py` downloads the files it needs directly from the dataset's figshare record (article 28136294). It fetches only `cgm.csv`, the E4 `EDA`, `TEMP`, `HR` and `ACC` files and 25 `.pkl` clips per participant, not the whole archives. It then writes one table per participant, `<subject>_pipeline_table.csv`, for `c1s01` to `c1s05` and `c2s01` to `c2s05`. Each table has one row per CGM reading with the columns `Index, time, glucose, EDA, TEMP, HR, activity`:

- The E4 clock is shifted to match the CGM file. The offset is found per participant by matching E4 EDA to the dataset's processed clips: 5 hours for nine participants, 6 hours for c2s05.
- `EDA`, `TEMP` and `HR` are the mean of the 5 minutes before each reading, kept only if at least 3 of the 5 minutes had data. `activity` is the same 5-minute mean of the per-minute standard deviation of the ACC magnitude.

All other scripts start from these tables. Keep the tables outside the repository, or in a `data/` folder inside it (`data/` and `*_pipeline_table.csv` are ignored by git).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code was run with Python 3.15.0 and the package versions in `requirements.txt`.

Set `THESIS_BASE` to the folder that holds (or will hold) the tables:

```bash
mkdir -p data
export THESIS_BASE="$PWD/data"
```

All scripts read their input from `THESIS_BASE` and write their output files into the same folder. If `THESIS_BASE` is not set, the scripts fall back to `~/Desktop/data test`, the folder used for the thesis.

## Run order

```bash
./run_all.sh --prepare   # first time: download the data and build the tables (about 20 minutes)
./run_all.sh             # later runs: start from the tables already in THESIS_BASE
```

`--prepare` overwrites any pipeline tables already in `THESIS_BASE`. One by one, the order is:

```bash
python scripts/01_prepare_and_permutation.py   # needs internet access
python scripts/00_counts.py
python scripts/02_lag_curves.py
python scripts/03_three_conditions.py
python scripts/04_sensitivity.py
python scripts/05_extra_tests.py               # needs three_conditions.csv from 03
python scripts/06_fig43.py                     # needs three_conditions.csv from 03
```

`00_counts.py` is numbered 00 because it describes the data. It still needs the tables from 01. All random steps use fixed seeds (0 in script 01, 1 in scripts 02 to 04), so the output is the same on every run.

## Scripts, outputs and thesis tables

| Script | Output files | Thesis |
|---|---|---|
| `01_prepare_and_permutation.py` | `<subject>_pipeline_table.csv`, `pipeline_results.csv`; clock offsets and permutation tries printed | Table 4.3; clock offset in Table 4.1; tries in Table 4.2 |
| `00_counts.py` | `counts.csv`; comparison with the thesis values printed | Tables 4.1 and 4.2 |
| `02_lag_curves.py` | `figure1_lag_curves.png` (and `figure2_h2_differences.png` if `h2_results.csv` is present; not used in the thesis) | Figure 4.1 |
| `03_three_conditions.py` | `three_conditions.csv`, `recovery_check.csv`; bootstrap intervals printed | Tables 4.4, 4.5, 4.6, 4.7 |
| `04_sensitivity.py` | `sensitivity.csv` | Table 4.8 |
| `05_extra_tests.py` | `extra_tests_results.txt`, `fig42_scatter.png` | Tables 4.9 to 4.13, Figure 4.2 |
| `06_fig43.py` | `fig43_differences.png` | Figure 4.3 |

The `results/` folder holds the output files used in the thesis. `h2_results.csv` is from an earlier held-out test that the thesis does not report. The script that made it is not included.

## Method details worth knowing

- **Permutation test (Table 4.3):** the wearable series is shifted circularly by a random 72 to 863 steps. numpy's `integers(72, 864)` never returns the upper value 864. A shift is accepted only if at least 70 percent of the original glucose–signal pairs still overlap. 300 shifts are accepted. The statistic is the largest absolute correlation over lags -12 to +12 steps, and p = (count + 1) / 301.
- **Shaded band in Figure 4.1:** the 2.5th and 97.5th percentiles, lag by lag, of 200 accepted shifts drawn with the same rules (seed 1). These are not the same draws as the permutation test.

## Note on authorship

The scripts were written with the assistance of an AI tool (Claude, Anthropic). The author ran and checked them and used them for the thesis.
