"""Identical stratified train/test index split for serial and MPI (statistical comparability)."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from common.constants import RANDOM_STATE, TEST_SIZE


def stratified_indices(y: np.ndarray):
    """Return (idx_train, idx_test) with same contract as sklearn stratify."""
    n = y.shape[0]
    idx = np.arange(n, dtype=np.int64)
    return train_test_split(
        idx,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def apply_split(X_num, X_cat, y, idx_train, idx_test):
    return (
        X_num[idx_train],
        X_cat[idx_train],
        y[idx_train],
        X_num[idx_test],
        X_cat[idx_test],
        y[idx_test],
    )
