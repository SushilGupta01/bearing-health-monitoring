"""Bearing kinematics: characteristic defect frequencies and vector arithmetic."""
from __future__ import annotations

import numpy as np

from .config import (
    CONTACT_ANGLE_DEG,
    N_ROLLERS,
    PITCH_DIAMETER_IN,
    ROLLER_DIAMETER_IN,
    SHAFT_RPM,
)

FAULT_MODES = ("outer race", "inner race", "roller element")


def fault_frequencies(
    rpm: float = SHAFT_RPM,
    n_rollers: int = N_ROLLERS,
    roller_diameter: float = ROLLER_DIAMETER_IN,
    pitch_diameter: float = PITCH_DIAMETER_IN,
    contact_angle_deg: float = CONTACT_ANGLE_DEG,
) -> dict[str, float]:
    """Return shaft, cage (FTF), outer-race (BPFO), inner-race (BPFI) and ball-spin (BSF) frequencies in Hz."""
    fr = rpm / 60.0
    ratio = roller_diameter / pitch_diameter * np.cos(np.radians(contact_angle_deg))
    return {
        "shaft": fr,
        "FTF": fr / 2.0 * (1.0 - ratio),
        "BPFO": n_rollers * fr / 2.0 * (1.0 - ratio),
        "BPFI": n_rollers * fr / 2.0 * (1.0 + ratio),
        "BSF": pitch_diameter / (2.0 * roller_diameter) * fr * (1.0 - ratio**2),
    }


def fault_signature_frequencies(**kwargs) -> dict[str, float]:
    """Impact repetition rate expected in the envelope spectrum for each failure mode.

    A roller defect strikes both races once per roller revolution, so it repeats at 2 x BSF.
    """
    f = fault_frequencies(**kwargs)
    return {"outer race": f["BPFO"], "inner race": f["BPFI"], "roller element": 2.0 * f["BSF"]}


def diagnostic_signatures(**kwargs) -> dict[str, dict[str, float]]:
    """Envelope-spectrum frequencies that count as evidence for each failure mode.

    A damaged roller strikes the races at 2 x BSF, and it may also show at BSF. It travels around
    with the cage, so it enters the load zone once per cage revolution: its impacts are often
    amplitude-modulated at the cage frequency (FTF), and FTF lines can dominate the envelope
    spectrum. (A cracked cage gives FTF lines too, which this check cannot tell apart.)
    """
    f = fault_frequencies(**kwargs)
    return {
        "outer race": {"BPFO": f["BPFO"]},
        "inner race": {"BPFI": f["BPFI"]},
        "roller element": {"2xBSF": 2.0 * f["BSF"], "BSF": f["BSF"], "FTF": f["FTF"]},
    }


def vector_magnitude(*axes: np.ndarray) -> np.ndarray:
    """Magnitude of the acceleration vector built from the available axes: sqrt(ax^2 + ay^2 + ...)."""
    stacked = np.stack([np.asarray(a, dtype=float) for a in axes])
    return np.sqrt(np.sum(stacked**2, axis=0))
