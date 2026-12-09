"""Find and read IMS snapshot files.

Each snapshot is a plain-text file named by its timestamp (e.g. ``2004.02.12.10.32.39``),
with one row per sample and one whitespace-separated column per accelerometer channel.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EXPERIMENTS

TIMESTAMP_FORMAT = "%Y.%m.%d.%H.%M.%S"
_TIMESTAMP_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")


def parse_timestamp(name: str) -> datetime:
    return datetime.strptime(name, TIMESTAMP_FORMAT)


def list_snapshots(folder: str | Path) -> list[Path]:
    """Snapshot files in a folder, in time order (the fixed-width names sort chronologically)."""
    folder = Path(folder)
    files = [p for p in folder.iterdir() if p.is_file() and _TIMESTAMP_RE.match(p.name)]
    return sorted(files, key=lambda p: p.name)


def load_snapshot(path: str | Path) -> np.ndarray:
    """Read one snapshot as an array of shape (n_samples, n_channels)."""
    frame = pd.read_csv(path, sep=r"\s+", header=None, dtype=np.float64, engine="c")
    return frame.to_numpy()


def discover_experiments(root: str | Path) -> dict[int, Path]:
    """Locate the folder holding each IMS test under ``root``.

    The archives unpack to different layouts (``1st_test/``, ``2nd_test/``, ``4th_test/txt/``,
    or nested copies on Kaggle), so folders are matched by the date of their first snapshot.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Data folder not found: {root}")
    found: dict[int, Path] = {}
    for folder in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        snaps = list_snapshots(folder)
        if not snaps:
            continue
        prefix = snaps[0].name[:7]
        for spec in EXPERIMENTS.values():
            if prefix == spec.start_prefix and spec.experiment_id not in found:
                found[spec.experiment_id] = folder
    if not found:
        raise FileNotFoundError(
            f"No IMS snapshot folders found under {root}. Extract the dataset there first "
            "(see README: 'Get the data')."
        )
    return found
