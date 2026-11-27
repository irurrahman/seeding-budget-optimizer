"""Seeding budget optimizer: how much free product to give away, where, and what it must earn."""
from .config import Config, Tier, load_config
from .optimizer import allocate, build_draws, frontier, key_plans
from .forecasting import BaselineForecaster, QuantileForecast, get_forecaster
from .retention import SBG, fit_sbg, sbg_from_anchors

__all__ = ["Config", "Tier", "load_config", "SBG", "fit_sbg", "sbg_from_anchors",
           "build_draws", "allocate", "frontier", "key_plans",
           "get_forecaster", "BaselineForecaster", "QuantileForecast"]
__version__ = "0.3.0"
