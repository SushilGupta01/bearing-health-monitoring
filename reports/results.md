# Results

## Data

- Snapshots processed: **9,461** (20 kHz, 1-second snapshots)
- Bearings monitored: **12**
- Features per snapshot: **21**

| Test | Snapshots | Start | End | Duration |
|---|---|---|---|---|
| 1 | 2,156 | 2003-10-22 12:06:24 | 2003-11-25 23:39:56 | 34.5 days |
| 2 | 982 | 2004-02-12 10:32:39 | 2004-02-19 06:02:39 | 6.8 days |
| 3 | 6,323 | 2004-03-04 09:27:46 | 2004-04-18 02:32:55 | 44.7 days |

## Diagnostics: bearings with a documented failure

| Bearing | Documented failure | Alarm time | Lead time before failure | Identified mode | Evidence (envelope peak) | Correct |
|---|---|---|---|---|---|---|
| T1-B3 | inner race | 2003-11-14 23:48:46 | 11.0 days | inner race | BPFI: 293.9 Hz (expected 296.9), 4.5x background | yes |
| T1-B4 | roller element | 2003-11-17 19:52:30 | 8.2 days | roller element | FTF: 14.7 Hz (expected 14.8), 11.6x background | yes |
| T2-B1 | outer race | 2004-02-16 03:32:39 | 3.1 days | outer race | BPFO: 230.5 Hz (expected 236.4), 14.0x background | yes |
| T3-B3 | outer race | 2004-03-28 23:01:57 | 20.1 days | outer race | BPFO: 230.5 Hz (expected 236.4), 9.5x background | yes |

### Two-stage timeline: anomaly, then confirmed fault

Stage 1 is the health-index alarm (the bearing left its healthy range). Stage 2 steps through
post-alarm windows (up to 36 snapshots, about 6 hours) and confirms a fault once the envelope
spectrum names the same one in 2 windows in a row. The health index can move before a defect
is large enough to show its own frequency, and a sensor also hears the other bearings on its
shaft: if stage 2 names a different fault than the whole-period check above, that is the usual
cause.

| Bearing | Stage 1: anomaly | Stage 2: fault confirmed | Confirmed as | Evidence | Correct |
|---|---|---|---|---|---|
| T1-B3 | 11.0 days before failure | 10.0 days before failure | roller element | FTF 14.7 Hz, 3.9x | no |
| T1-B4 | 8.2 days before failure | 7.7 days before failure | roller element | FTF 14.7 Hz, 4.4x | yes |
| T2-B1 | 3.1 days before failure | 2.6 days before failure | outer race | BPFO 230.5 Hz, 7.0x | yes |
| T3-B3 | 20.1 days before failure | 2.6 days before failure | inner race | BPFI 294.9 Hz, 4.4x | no |

Healthy bearings whose sensor later showed a fault signature (vibration from the failing
bearing travels through the shaft and housing): T1-B1 (roller element, FTF 4.2x), T1-B2 (roller element, FTF 4.7x), T2-B4 (outer race, BPFO 5.3x), T3-B1 (outer race, BPFO 3.5x), T3-B2 (roller element, FTF 3.4x), T3-B4 (outer race, BPFO 13.0x)

### Alarms in each test

All four bearings in a test sit on one shaft, so a failing bearing's vibration reaches every
sensor. A healthy-bearing alarm counts as a **false alarm** only if it comes before the failed
bearing's alarm; later ones are the spreading damage being picked up.

| Test | First bearing to alarm | Was it the failed bearing? |
|---|---|---|
| 1 | T1-B3 | yes |
| 2 | T2-B1 | yes |
| 3 | T3-B3 | yes |

- False alarms (healthy bearing before the failed one): **0 of 8**
- Healthy bearings alarming after the failed one: 8 of 8 (T1-B1, T1-B2, T2-B2, T2-B3, T2-B4, T3-B1, T3-B2, T3-B4)

### Sensitivity to the alarm settings

| Healthy baseline (fraction of test) | Readings in a row | First alarm on failed bearing | Failures detected | Median lead time | False alarms |
|---|---|---|---|---|---|
| 0.05-0.30 | 3 | 1/3 | 4/4 | 8.8 days | 4/8 |
| 0.05-0.30 | 6 | 1/3 | 4/4 | 5.0 days | 4/8 |
| 0.05-0.50 | 3 | 3/3 | 4/4 | 9.6 days | 0/8 |
| 0.05-0.50 | 6 | 3/3 | 4/4 | 5.1 days | 0/8 |

## Prognostics: remaining useful life after the alarm (leave-one-bearing-out)

| Model | MAE (hours) | RMSE (hours) | Mean error (% of post-alarm life) |
|---|---|---|---|
| baseline | 130.8 | 136.4 | 89% |
| exponential | 186.1 | 277.2 | 82% |
| random_forest | 76.7 | 95.4 | 36% |

## Resume bullets with your numbers (LaTeX)

```latex
  \item Developed Python algorithms to assess machinery health state from 9,461 run-to-failure vibration snapshots (20 kHz accelerometers, 12 bearings, NASA IMS dataset) at 2,000 RPM and 6,000 lb radial load.
  \item Extracted 21 time/frequency-domain features from raw signals (RMS, kurtosis, crest factor, percentiles, FFT band energy, x/y acceleration vector magnitude) and computed fault frequencies from bearing geometry.
  \item Built a PCA-based health index (Hotelling's T$^2$, 99th-percentile healthy-baseline threshold) that flagged the failing bearing first in 3/3 tests with no false alarms, a median of 9.6 days before failure; matched 4/4 documented failure modes via envelope-spectrum peaks.
  \item Built a prognostic Remaining Useful Life (RUL) model (exponential degradation fit vs.\ Random Forest) with leave-one-bearing-out validation; the Random Forest reached 36\% mean RUL error vs.\ 89\% for a naive baseline.
```

Check each claim against the tables above before pasting. If a number looks weak, say what it
is honestly; an interviewer will ask how you measured it.

