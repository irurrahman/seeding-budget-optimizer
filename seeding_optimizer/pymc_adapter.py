"""Optional: fit retention with PyMC-Marketing's Bayesian sBG model.

Requires ``pip install pymc-marketing`` (Python >= 3.12). Not needed for the
default NumPy/SciPy pipeline; use it when you have customer-level data and want
full posterior uncertainty instead of the Laplace approximation in
:func:`seeding_optimizer.retention.fit_sbg`.

Experimental: written against the documented ``ShiftedBetaGeoModel`` API but
not exercised in this repository's tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .retention import SBG


def fit_with_pymc_marketing(customers: pd.DataFrame, method: str = "map",
                            **sampler_kwargs) -> dict[str, tuple[SBG, np.ndarray]]:
    """Fit ``ShiftedBetaGeoModel`` with one cohort per channel.

    ``customers`` needs ``customer_id, recency, T, cohort`` (cohort = channel name).
    Returns ``{channel: (SBG at posterior mean, cov of (log alpha, log beta))}``,
    the same shape that :func:`seeding_optimizer.optimizer.build_draws` accepts.
    """
    try:
        from pymc_marketing.clv import ShiftedBetaGeoModel
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pip install pymc-marketing to use this adapter") from exc

    model = ShiftedBetaGeoModel(data=customers)
    model.fit(method=method, **sampler_kwargs)
    post = model.idata.posterior
    out = {}
    for cohort in post["alpha"].coords["cohort"].values:
        a = post["alpha"].sel(cohort=cohort).values.ravel()
        b = post["beta"].sel(cohort=cohort).values.ravel()
        logs = np.log(np.column_stack([a, b]))
        cov = np.cov(logs.T) if len(a) > 1 else np.eye(2) * 0.01
        out[str(cohort)] = (SBG(float(a.mean()), float(b.mean())), cov)
    return out
