"""Engram — facts written into a model's weights, not into its context window."""

__version__ = "0.1.0"

from .config import SYSTEM, TrainConfig
from .examples import Memory

__all__ = ["Memory", "TrainConfig", "SYSTEM", "__version__"]
