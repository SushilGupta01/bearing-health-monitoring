# Machinery Health Monitoring: Bearing Fault Diagnosis & RUL Prediction

Python algorithms that read raw accelerometer data from rolling-element bearings run to failure,
decide when each bearing leaves its healthy state, identify which component is failing, and
predict how long it has left (Remaining Useful Life, RUL).

Data: the NASA IMS bearing dataset. Four Rexnord ZA-2115 bearings per test, 2,000 RPM,
6,000 lb radial load, 1-second snapshots at 20 kHz, three run-to-failure tests.

## Results (NASA IMS data, 9,461 snapshots, 12 bearings)

Full tables: [`reports/results.md`](reports/results.md). Interactive view: `reports/dashboard.html`.

**Detection and diagnosis.** The health index flagged the failing bearing first in all 3 tests,
with no healthy bearing alarming before it.

| Bearing | Documented failure | Alarm lead time | Identified mode | Envelope-spectrum evidence |
|---|---|---|---|---|
| T1-B3 | inner race | 11.0 days | inner race | BPFI peak at 293.9 Hz, 4.5× background |
| T1-B4 | roller element | 8.2 days | roller element | cage (FTF) peak at 14.7 Hz, 11.6× background |
| T2-B1 | outer race | 3.1 days | outer race | BPFO peak at 230.5 Hz, 14.0× background |
| T3-B3 | outer race | 20.1 days | outer race | BPFO peak at 230.5 Hz, 9.5× background |

Median lead time 9.6 days. The identified mode uses envelope spectra spread over the whole
post-alarm period, so it is a diagnosis made with hindsight. Scanning forward from the alarm
and stopping at the first repeated signature (`results.md`, "Two-stage timeline") gets 2 of 4
right: T1-B3's sensor first hears its neighbour B4's roller fault, and T3-B3 first shows a
weak inner-race-like peak.

**Remaining useful life after the alarm** (leave-one-bearing-out):

| Model | MAE (hours) | Mean error (% of post-alarm life) |
|---|---|---|
| naive baseline | 130.8 | 89 % |
| exponential fit | 186.1 | 82 % |
| Random Forest | 76.7 | 36 % |

![Health index](reports/figures/health_index.png)
![Envelope spectra](reports/figures/envelope_spectra.png)

## How it works

```
raw snapshots ──► 21 features per bearing ──► health index (PCA, Hotelling's T²)
 (20 kHz, x/y)     time, spectral, envelope,      fitted on each bearing's healthy baseline
                   vector magnitude                       │
                                                          ▼
                     alarm = 3 readings in a row above the 99th percentile of healthy T²
                                                          │
                        ┌─────────────────────────────────┴───────────────────────────┐
                        ▼                                                             ▼
          DIAGNOSIS: envelope spectrum of post-alarm          PROGNOSIS: RUL from the alarm onward
          snapshots, peaks at BPFO / BPFI /                   baseline vs exponential fit vs Random Forest,
          2×BSF, BSF, FTF name the damaged component          leave-one-bearing-out validation
```

1. **Features** (`src/bhm/features.py`). For each snapshot and bearing:
   - RMS, standard deviation, peak, peak-to-peak, crest factor, kurtosis, skewness, shape and
     impulse factors, and the 95th/99th percentiles of |a|.
   - Welch-spectrum energy in 0–1, 1–3, 3–6 and 6–10 kHz, plus the spectral centroid.
   - Envelope-spectrum peak ratios at the outer-race, inner-race and roller defect frequencies.
   - RMS and 99th percentile of the acceleration vector magnitude √(ax² + ay²). Test 1 has
     two axes per bearing; tests 2 and 3 have one.

   Snapshots where every sensor is near-silent (the rig was stopped) are dropped.
2. **Health index** (`health_index.py`). Scale-type features are log-transformed. Each bearing
   gets its own `StandardScaler` and `PCA` (95 % of variance), fitted on 5–50 % of the test
   duration, when the bearing is assumed healthy. The health index is Hotelling's T² divided by
   the 99th percentile of *out-of-fold* baseline T², so the alarm limit is 1. Out-of-fold
   scoring stops the limit from being set too low on the data it was fitted to.

   Why 5–50 %: test 1 was run in sessions with restarts, and test 3 drifts slowly, so a
   5–30 % window misses normal variation and healthy bearings alarm early (see the sensitivity
   table in `results.md`).
3. **Alarms** (`diagnostics.py`). An alarm is raised after 3 consecutive readings above the
   limit, counted only after the baseline window. Lead time = failure time − alarm time.
   All four bearings in a test share one shaft, so once a bearing is badly damaged every
   sensor picks it up. A healthy-bearing alarm counts as a false alarm only if it comes before
   the failed bearing's alarm.
4. **Failure mode** (`diagnostics.py`). A simplified kurtogram picks the most impulsive
   frequency band. Envelope spectra from 12 post-alarm snapshots are averaged. For each
   failure mode, the highest peak near its defect frequency is compared with the local
   background (±20 Hz):
   - the search window runs from 4 % below to 1 % above the kinematic frequency, because
     rollers slip: the outer-race peak in this data sits at ~230 Hz, not 236.4 Hz;
   - a roller defect counts if it shows at 2×BSF, BSF or the cage frequency (FTF), since a
     damaged roller travels with the cage and its impacts pulse once per cage turn;
   - a mode is named when its best peak is at least 3× the background.

   A second step (`confirm_faults`) scans forward from the alarm in short windows and records
   when the same fault first shows in 2 windows in a row.
5. **RUL** (`rul.py`). For every failed bearing that raised an alarm, three predictors are
   evaluated with `LeaveOneGroupOut` (train on the other bearings, test on the held-out one):
   - a naive baseline: the typical post-alarm life minus the time elapsed,
   - an exponential degradation model: a straight-line fit to log(HI), extrapolated to the
     failure level learned from the training bearings,
   - a `RandomForestRegressor` on baseline-standardized features and health-index trends.

   Errors are reported in hours and as a % of each bearing's post-alarm life.
6. **Outputs** (`pipeline.py`):
   - `reports/results.md` and `results.json`, with tables and **resume bullets filled in with
     your numbers**,
   - Matplotlib figures in `reports/figures/`,
   - an interactive Bokeh dashboard, `reports/dashboard.html` (static HTML, no server needed).

### Bearing defect frequencies (ZA-2115 at 2,000 RPM)

| Defect | Formula | Frequency |
|---|---|---|
| Outer race (BPFO) | (n·fr/2)(1 − (d/D)cos φ) | 236.4 Hz |
| Inner race (BPFI) | (n·fr/2)(1 + (d/D)cos φ) | 296.9 Hz |
| Roller spin (BSF) | (D/2d)·fr·(1 − ((d/D)cos φ)²) | 139.9 Hz (impacts at 2×BSF = 279.8 Hz) |
| Cage (FTF) | (fr/2)(1 − (d/D)cos φ) | 14.8 Hz |

n = 16 rollers, d = 0.331 in, D = 2.815 in, φ = 15.17°, fr = 33.3 Hz.

## Get the data

1. Download the **IMS Bearing dataset** (about 1 GB):
   - from NASA's legacy data link, `https://data.nasa.gov/docs/legacy/IMS.zip`,
   - or from the NASA Prognostics Center of Excellence Data Set Repository (item "Bearings"),
   - or from Kaggle (search "NASA bearing dataset").
2. Extract everything into `data/IMS/`. The NASA zip contains one `.rar` archive per test;
   open them with any unarchiver (for example `brew install sevenzip`, then `7zz x file`).
   The folder layout doesn't matter: the loader finds each test by the date in its file names
   (the third test unpacks as `4th_test/txt`).

About 6 GB unpacked, 9,464 text files.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m bhm all --data data/IMS --out reports          # about 3-10 min, uses all CPU cores
```

Or step by step:

```bash
python -m bhm extract --data data/IMS --features data/features.parquet
python -m bhm analyze --features data/features.parquet --out reports
```

Options: `--baseline 0.05 0.50` sets the healthy window, `--persistence 3` sets how many
readings in a row raise an alarm, and `--no-diagnose` skips the envelope check.

**Dry run without the real data:**

```bash
python -m bhm synthetic --out data/synthetic
python -m bhm all --data data/synthetic --out reports/synthetic
```

The synthetic data is only for checking that the code runs. Its numbers are marked as
synthetic and must not be reported.

## Tests

```bash
pytest -q
```

The 21 tests cover:
- fault frequencies against published IMS values,
- feature maths (sine and Gaussian kurtosis, band energy, envelope demodulation),
- slip-tolerant peak search and roller detection from cage-frequency pulsing,
- dropping stopped-rig snapshots,
- alarm persistence, false-alarm counting and health-index calibration,
- RUL extrapolation and rolling slopes,
- a full pipeline run on synthetic data in the IMS file format.

## Project layout

```
src/bhm/
  config.py        dataset constants and analysis defaults
  physics.py       defect frequencies, vector magnitude
  loader.py        find test folders, read snapshot files
  features.py      21 features per bearing per snapshot (parallel extraction)
  health_index.py  PCA / Hotelling's T² health index
  diagnostics.py   alarms, kurtogram band selection, envelope-spectrum fault identification
  rul.py           RUL dataset, exponential and Random Forest models, leave-one-bearing-out
  plots.py         Matplotlib report figures
  dashboard.py     Bokeh dashboard
  pipeline.py      end-to-end run, results.md / results.json
  synthetic.py     IMS-format synthetic data for testing
tests/             unit and end-to-end tests
reports/           outputs (results, figures, dashboard)
```

## Limitations

- Only 4 bearings failed, so RUL validation uses 4 folds. Two of them (test 1, bearings 3 and
  4) come from the same run.
- Speed and load were constant. On field equipment with changing operating conditions,
  features should first be normalized for each operating regime.
- The healthy baseline is 5–50 % of each test's *total* duration. That uses the test length,
  which a live system would not know, and the window was chosen after looking at these same
  three tests. With 5–30 % the method flags the failed bearing first in only 1 of 3 tests and
  4 of 8 healthy bearings alarm early. A live system would use a fixed number of days after
  installation instead.
- Every healthy bearing eventually alarms, after the failed one, because damage vibration
  travels through the shared shaft. Telling them apart needs the envelope check or a
  comparison across sensors.
- Fault identification is reliable over the whole post-alarm period (4 of 4) but not yet at
  the earliest moment (2 of 4), mainly because a sensor also hears its neighbours.
- The RUL errors are large in absolute terms (36 % of post-alarm life for the best model),
  which is typical with only 4 failures to learn from.
