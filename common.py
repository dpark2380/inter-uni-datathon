"""Backward-compatibility wrapper. Exposes utilities from src.common."""

import sys
from pathlib import Path

# Ensure root directory is on sys.path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common import (
    AMT,
    BILL,
    CATS,
    DATA_DIR,
    ID,
    OUT,
    PAY,
    ROOT,
    SEED,
    TARGET,
    clean,
    features,
    folds,
    load,
    load_predictions,
    save,
    score,
)

__all__ = [
    "AMT",
    "BILL",
    "CATS",
    "DATA_DIR",
    "ID",
    "OUT",
    "PAY",
    "ROOT",
    "SEED",
    "TARGET",
    "clean",
    "features",
    "folds",
    "load",
    "load_predictions",
    "save",
    "score",
]
