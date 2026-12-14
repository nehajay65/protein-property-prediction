"""Protein property prediction from sequence and structure.

Phase 1: antibody developability (Jain et al. 2017).
Phase 2: protein thermostability (FLIP benchmark).
"""

__version__ = "0.1.0"

from ppp import data, evaluate, models, splits  # noqa: F401

__all__ = ["data", "evaluate", "models", "splits"]
