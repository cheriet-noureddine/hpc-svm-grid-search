"""
Serial baseline: no MPI, multiprocessing, joblib, or OpenMP directives.
Same stratified split and manual preprocessing as the MPI driver.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.constants import C_VALUES, GAMMA_VALUES
from common.io_data import load_adults
from common.preprocess import fit_category_maps, fit_numeric_stats, transform_full
from common.split import apply_split, stratified_indices
from grid_search import grid_search


def main():
    X_num, X_cat, y = load_adults()
    idx_tr, idx_te = stratified_indices(y)
    X_num_tr, X_cat_tr, y_tr, X_num_te, X_cat_te, y_te = apply_split(
        X_num, X_cat, y, idx_tr, idx_te
    )

    print("Train labels distribution:", np.bincount(y_tr))
    print("Test labels distribution:", np.bincount(y_te))

    t0 = time.perf_counter()
    mean, std = fit_numeric_stats(X_num_tr)
    maps, sizes, total_oh = fit_category_maps(X_cat_tr)
    encoding = (mean, std, maps, sizes, total_oh)
    X_train = transform_full(X_num_tr, X_cat_tr, encoding)
    X_test = transform_full(X_num_te, X_cat_te, encoding)
    prep_s = time.perf_counter() - t0

    grid_search(
        X_train,
        y_tr,
        X_test,
        y_te,
        C_VALUES,
        GAMMA_VALUES,
        preprocess_time_s=prep_s,
    )


if __name__ == "__main__":
    main()
