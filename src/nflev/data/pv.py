"""Photovoltaic generation shape for the Netherlands (hourly capacity factor,
one year), as bundled in the pinned ev2gym==2.0.0 wheel (see sources.py).

The file follows the Renewables.ninja export format (UTC time, local time,
output per unit of installed capacity). Times are converted to Central
European *standard* time (UTC+1), as for the prices, and days are matched by
day of year, as for the household loads. The hourly values are interpolated
linearly to the 15-min resolution of the load profile.
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from .sources import ensure_data

PV_FILE = "ev2gym/data/pv_netherlands.csv"
HOURS_PER_YEAR = 365 * 24


@functools.lru_cache(maxsize=1)
def pv_profile() -> np.ndarray:
    """(8760,) capacity factor in [0, 1], indexed by hour of the year in CET."""
    root = ensure_data(verbose=False)
    raw = pd.read_csv(root / PV_FILE)["electricity"].values.astype(float)
    if raw.shape != (HOURS_PER_YEAR,) or raw.min() < 0 or raw.max() > 1:
        raise RuntimeError(f"unexpected PV data: shape {raw.shape}")
    return np.roll(raw, 1)                         # UTC -> CET standard time


def pv_window(day_of_year: int, start_hour: int, hours: int) -> np.ndarray:
    """Capacity factor at 15-min resolution for `hours` hours from `start_hour`
    on the given day of year (1-based), wrapping around the year end."""
    prof = pv_profile()
    start = ((day_of_year - 1) % 365) * 24 + start_hour
    t = start + np.arange(hours * 4) / 4.0
    i = np.floor(t).astype(int)
    w = t - i
    return (1.0 - w) * prof[i % prof.size] + w * prof[(i + 1) % prof.size]
