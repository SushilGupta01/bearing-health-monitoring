# Technical Report: Bearing Health Monitoring on the NASA IMS Run-to-Failure Data

*Author: Sushil Kumar Gupta · Date: ____ · Code: github.com/SushilGupta01/bearing-health-monitoring*

Aim for 4–6 pages. Write it for an engineer who knows machines but hasn't seen your code. Take
every number from `reports/results.md`.

## 1. Summary (5 sentences)
What was monitored, what you built, the main detection result (lead time, false alarms), the
failure-mode result, and the RUL result compared with the baseline.

## 2. Problem and data
- Why bearing health matters: unplanned downtime, and the cost of a missed failure versus a
  false alarm.
- The test rig: 4 ZA-2115 bearings, 2,000 RPM, 6,000 lb radial load, accelerometers on the
  housings.
- The data: number of snapshots per test, 20 kHz, 20,480 samples, 10-minute interval, and
  the documented failures.
- Data checks you made: file counts (9,464), the 5-minute interval at the start of test 1,
  test 1's sessions with restarts, running-in transients, and the 3 stopped-rig snapshots
  you dropped.

## 3. Physics and features
- The defect-frequency formulas and the values at 2,000 RPM (table in the README).
- Why each feature group responds to damage:
  - kurtosis and crest factor react to early impacts,
  - RMS and band energy react to damage that has spread,
  - envelope peaks show which component is damaged.
- Figure: `figures/feature_trends.png`
- Figure: `figures/kurtosis_histograms.png`. Describe how the distribution shifts and widens.

## 4. Diagnostic method
- Baseline window (5–50 % of each test) and why a shorter one failed, log transform,
  standardization, PCA (variance kept), Hotelling's T².
- Threshold: the 99th percentile of out-of-fold baseline T², and why out-of-fold.
- Persistence rule and the trade-off between false alarms and lead time. Include the
  sensitivity table from `results.md`.
- Envelope analysis: kurtogram band, slip-tolerant peak search, local background, and why a
  roller fault can show at the cage frequency.
- Figure: `figures/health_index.png`

## 5. Diagnostic results
- Table: bearing, documented failure, alarm time, lead time, identified mode, correct?
- The first bearing to alarm in each test, and why later alarms on healthy bearings are
  damage travelling through the shared shaft rather than false alarms.
- Figure: `figures/envelope_spectra.png`
- The two-stage timeline: the health index moves first; the fault signature becomes clear
  later. Discuss honestly that the earliest repeated signature names the right fault for
  only 2 of 4 bearings, and why (a sensor hears its neighbours).

## 6. Prognostic method and results
- RUL definition, starting at the alarm.
- The three models (baseline, exponential, Random Forest) and leave-one-bearing-out
  validation, including why random splits would leak information.
- Table: MAE, RMSE and % error for each model.
- Figure: `figures/rul_predictions.png`
- Which model helps, where it fails (early or late after the alarm), and why.

## 7. Limitations and next steps
- Few failures, constant operating conditions, and a baseline window that uses the test
  length and was tuned on the same three tests.
- Next steps:
  - validate on another dataset (e.g. XJTU-SY or the PRONOSTIA/FEMTO bearings),
  - normalize by operating condition,
  - give RUL uncertainty intervals,
  - learn the alarm threshold from cost.

## Appendix
Settings used (`results.json` → `settings`), software versions, and how to reproduce
(`python -m bhm all ...`).
