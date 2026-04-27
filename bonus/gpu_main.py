"""
GPU bonus implementation (CUDA path via RAPIDS cuML).

Run from repository root:
  python bonus/gpu_main.py

Requirements (CUDA machine):
  - cupy
  - cuml (RAPIDS)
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


def _require_cuda_stack():
    try:
        import cupy as cp
        from cuml.svm import SVC as CuMLSVC
    except Exception as exc:
        raise SystemExit(
            "CUDA GPU stack not found.\n"
            "Install GPU packages on a CUDA-enabled machine, for example:\n"
            "  pip install cupy-cuda12x\n"
            "  pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com\n"
            "Then rerun: python bonus/gpu_main.py"
        ) from exc
    return cp, CuMLSVC


def run_gpu_grid():
    cp, CuMLSVC = _require_cuda_stack()

    X_num, X_cat, y = load_adults()
    idx_tr, idx_te = stratified_indices(y)
    X_num_tr, X_cat_tr, y_tr, X_num_te, X_cat_te, y_te = apply_split(
        X_num, X_cat, y, idx_tr, idx_te
    )

    print("Train labels distribution:", np.bincount(y_tr))
    print("Test labels distribution:", np.bincount(y_te))

    t_prep0 = time.perf_counter()
    mean, std = fit_numeric_stats(X_num_tr)
    maps, sizes, total_oh = fit_category_maps(X_cat_tr)
    fit = (mean, std, maps, sizes, total_oh)
    X_train = transform_full(X_num_tr, X_cat_tr, fit)
    X_test = transform_full(X_num_te, X_cat_te, fit)
    prep_s = time.perf_counter() - t_prep0

    X_train_gpu = cp.asarray(X_train, dtype=cp.float32)
    X_test_gpu = cp.asarray(X_test, dtype=cp.float32)
    y_train_gpu = cp.asarray(y_tr, dtype=cp.int32)
    y_test_gpu = cp.asarray(y_te, dtype=cp.int32)

    best = (None, None, -1.0)
    t_grid0 = time.perf_counter()
    for C in C_VALUES:
        for gamma in GAMMA_VALUES:
            model = CuMLSVC(
                C=float(C),
                gamma=gamma,
                kernel="rbf",
                cache_size=1024,
            )
            model.fit(X_train_gpu, y_train_gpu)
            preds = model.predict(X_test_gpu)
            acc = float((preds == y_test_gpu).mean().item())
            if acc > best[2]:
                best = (C, gamma, acc)

    # Ensure all GPU ops have finished before timing.
    cp.cuda.runtime.deviceSynchronize()
    grid_s = time.perf_counter() - t_grid0
    total_s = prep_s + grid_s

    out_path = ROOT / "results" / "gpu_results.txt"
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"Best Params: C={best[0]}, gamma={best[1]}\n")
        f.write(f"Accuracy: {best[2]:.4f}\n")
        f.write(f"Preprocess time (CPU prep for GPU): {prep_s:.2f} seconds\n")
        f.write(f"Grid search time (GPU): {grid_s:.2f} seconds\n")
        f.write(f"Total time: {total_s:.2f} seconds\n")

    print(f"Best Params: C={best[0]}, gamma={best[1]}")
    print(f"Accuracy: {best[2]:.4f}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    run_gpu_grid()
