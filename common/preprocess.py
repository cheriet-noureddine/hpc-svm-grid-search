"""
Manual preprocessing (no sklearn preprocessing):
- train-set numeric standardization (z-score)
- manual one-hot encoding
Used sequentially in serial; row chunks are processed independently in MPI ranks.
"""

from __future__ import annotations

import numpy as np


def fit_numeric_stats(X_num_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit train-only z-score stats; keep zero-variance columns unchanged."""
    mean = np.asarray(X_num_train, dtype=np.float64).mean(axis=0)
    std = np.asarray(X_num_train, dtype=np.float64).std(axis=0)
    std[std == 0.0] = 1.0
    return mean, std


def fit_category_maps(X_cat_train: np.ndarray) -> tuple[list[dict[str, int]], list[int], int]:
    """
    Fit category -> column index within each categorical block (sorted uniques).
    Unknown values at transform time stay all-zero for that column block.
    """
    if X_cat_train.size == 0:
        return [], [], 0

    n_cat = X_cat_train.shape[1]
    maps: list[dict[str, int]] = []
    sizes: list[int] = []
    for j in range(n_cat):
        col = X_cat_train[:, j]
        uniq = sorted({str(v) for v in col.flat})
        maps.append({u: i for i, u in enumerate(uniq)})
        sizes.append(len(uniq))
    total_oh = int(sum(sizes))
    return maps, sizes, total_oh


def transform_chunk(
    X_num_chunk: np.ndarray,
    X_cat_chunk: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    maps: list[dict[str, int]],
    sizes: list[int],
    total_oh: int,
) -> np.ndarray:
    """
    Explicit row-major encoding: numeric columns copied, then per categorical
    column a one-hot block (no vectorized sklearn shortcuts).
    """
    n = X_num_chunk.shape[0]
    d_num = X_num_chunk.shape[1]
    out = np.zeros((n, d_num + total_oh), dtype=np.float64)
    out[:, :d_num] = (np.asarray(X_num_chunk, dtype=np.float64) - mean) / std

    if not maps:
        return out

    col_offset = d_num
    for j, cmap in enumerate(maps):
        width = sizes[j]
        idx = np.fromiter((cmap.get(str(v), -1) for v in X_cat_chunk[:, j]), dtype=np.int64, count=n)
        rows = np.nonzero(idx >= 0)[0]
        if rows.size:
            out[rows, col_offset + idx[rows]] = 1.0
        col_offset += width

    return out


def transform_full(
    X_num: np.ndarray,
    X_cat: np.ndarray,
    fit: tuple[np.ndarray, np.ndarray, list[dict[str, int]], list[int], int],
) -> np.ndarray:
    mean, std, maps, sizes, total_oh = fit
    return transform_chunk(X_num, X_cat, mean, std, maps, sizes, total_oh)
