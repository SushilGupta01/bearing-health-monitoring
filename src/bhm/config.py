"""Constants for the NASA IMS bearing run-to-failure experiments and analysis defaults."""
from __future__ import annotations

from dataclasses import dataclass

# --- Measurement setup (IMS readme) -------------------------------------------
FS = 20_000                 # accelerometer sampling rate, Hz
SNAPSHOT_SAMPLES = 20_480   # samples in each 1-second snapshot file
SHAFT_RPM = 2_000           # constant shaft speed
RADIAL_LOAD_LB = 6_000      # radial load applied by a spring mechanism

# Rexnord ZA-2115 double-row roller bearing geometry
N_ROLLERS = 16
ROLLER_DIAMETER_IN = 0.331
PITCH_DIAMETER_IN = 2.815
CONTACT_ANGLE_DEG = 15.17


@dataclass(frozen=True)
class ExperimentSpec:
    """One IMS run-to-failure test ("set" in the readme)."""

    experiment_id: int
    start_prefix: str                       # "YYYY.MM" of the first snapshot file name
    n_channels: int                         # columns in each snapshot file
    channels: dict[int, tuple[int, ...]]    # bearing -> column indices (x[, y])
    failures: dict[int, str]                # bearing -> documented failure mode


EXPERIMENTS: dict[int, ExperimentSpec] = {
    1: ExperimentSpec(1, "2003.10", 8, {1: (0, 1), 2: (2, 3), 3: (4, 5), 4: (6, 7)},
                      {3: "inner race", 4: "roller element"}),
    2: ExperimentSpec(2, "2004.02", 4, {1: (0,), 2: (1,), 3: (2,), 4: (3,)},
                      {1: "outer race"}),
    3: ExperimentSpec(3, "2004.03", 4, {1: (0,), 2: (1,), 3: (2,), 4: (3,)},
                      {3: "outer race"}),
}

# --- Feature extraction ---------------------------------------------------------
SPECTRAL_BANDS_HZ = ((0, 1000), (1000, 3000), (3000, 6000), (6000, 10000))
ENVELOPE_BAND_HZ = (2000, 9000)   # fixed demodulation band used for the feature table

# --- Diagnostics ----------------------------------------------------------------
# Fraction of each test's duration assumed healthy. 5-30 % proved too short on the real data:
# test 1 was recorded in sessions days apart with level shifts between them, and test 3 drifts
# slowly over 45 days, so healthy bearings crossed a limit learned from too little variation.
# NOTE: a fraction of the *total* duration uses knowledge of when each test ended; a deployed
# system would use a fixed commissioning period instead (see README, Limitations).
BASELINE_WINDOW = (0.05, 0.50)
PCA_VARIANCE = 0.95               # variance kept by the baseline PCA
ALARM_PERCENTILE = 99.0           # health-index limit = this percentile of baseline T^2
ALARM_PERSISTENCE = 3             # consecutive exceedances needed to raise an alarm
FAULT_MIN_RATIO = 3.0             # envelope peak / background needed to name a fault
DIAGNOSIS_SNAPSHOTS = 12          # snapshots averaged for the envelope-spectrum check
