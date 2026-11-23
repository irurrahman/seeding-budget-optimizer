"""Load cohort data for retention fitting.

Two accepted CSV layouts:

1. Aggregated: ``channel,month,alive`` (month 0 = activated users).
2. Customer-level (PyMC-Marketing ``ShiftedBetaGeoModel`` format):
   ``customer_id,recency,T,cohort``, where ``cohort`` holds the channel name.
   A customer still paying has ``recency == T``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_cohorts(path: str | Path) -> dict[str, np.ndarray]:
    df = pd.read_csv(path)
    if {"channel", "month", "alive"} <= set(df.columns):
        return {ch: g.sort_values("month")["alive"].to_numpy(float) for ch, g in df.groupby("channel")}
    if {"recency", "T", "cohort"} <= set(df.columns):
        return {ch: counts_from_customers(g["recency"].to_numpy(), int(g["T"].max()))
                for ch, g in df.groupby("cohort")}
    raise ValueError("CSV needs columns channel,month,alive or customer_id,recency,T,cohort")


def counts_from_customers(recency: np.ndarray, T: int) -> np.ndarray:
    """n_t = customers whose last paid month is >= t, for t = 0..T."""
    return np.array([(recency >= t).sum() for t in range(T + 1)], dtype=float)
