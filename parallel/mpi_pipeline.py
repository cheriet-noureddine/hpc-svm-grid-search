"""
MPI-only parallelism: Scatter/Gather for row-wise manual preprocessing,
then distributed (C, gamma) grid jobs. No joblib / multiprocessing.
"""

from __future__ import annotations

import itertools
import pickle
import time

import numpy as np

from common.constants import C_VALUES, GAMMA_VALUES
from common.io_data import load_adults
from common.preprocess import fit_category_maps, fit_numeric_stats, transform_chunk, transform_full
from common.split import apply_split, stratified_indices
from svm import SVM


def _bcast_pickled(comm, obj, rank: int):
    if rank == 0:
        blob_bytes = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        n = np.array([len(blob_bytes)], dtype=np.int32)
    else:
        n = np.empty(1, dtype=np.int32)
    comm.Bcast(n, root=0)
    count = int(n[0])
    buf = np.empty(count, dtype=np.uint8)
    if rank == 0:
        buf[:] = np.frombuffer(blob_bytes, dtype=np.uint8)
    comm.Bcast(buf, root=0)
    if rank == 0:
        return obj
    return pickle.loads(buf.tobytes())


def _scatter_row_chunks(comm, X_num, X_cat, rank: int):
    """Root splits rows into size chunks; each rank receives one ndarray pair."""
    size = comm.Get_size()
    if rank == 0:
        n = X_num.shape[0]
        splits = np.array_split(np.arange(n), size)
        num_chunks = [X_num[s] for s in splits]
        if X_cat.shape[1] == 0:
            cat_chunks = [np.empty((len(s), 0), dtype=object) for s in splits]
        else:
            cat_chunks = [X_cat[s] for s in splits]
    else:
        num_chunks = None
        cat_chunks = None
    local_num = comm.scatter(num_chunks, root=0)
    local_cat = comm.scatter(cat_chunks, root=0)
    return local_num, local_cat


def _gather_vstack(comm, local_X, rank: int):
    parts = comm.gather(local_X, root=0)
    if rank == 0:
        return np.vstack(parts)
    return None


def _bcast_array(comm, arr: np.ndarray | None, rank: int) -> np.ndarray:
    if rank == 0:
        shp = np.array(arr.shape, dtype=np.int64)
    else:
        shp = np.empty(2, dtype=np.int64)
    comm.Bcast(shp, root=0)
    if rank != 0:
        arr = np.empty(tuple(shp.tolist()), dtype=np.float64)
    comm.Bcast(arr, root=0)
    return arr


def _bcast_1d_int(comm, arr: np.ndarray | None, rank: int) -> np.ndarray:
    if rank == 0:
        n = np.array([arr.shape[0]], dtype=np.int64)
    else:
        n = np.empty(1, dtype=np.int64)
    comm.Bcast(n, root=0)
    if rank != 0:
        arr = np.empty(int(n[0]), dtype=np.int64)
    comm.Bcast(arr, root=0)
    return arr


def run_mpi(comm):
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        X_num, X_cat, y = load_adults()
        idx_tr, idx_te = stratified_indices(y)
        X_num_tr, X_cat_tr, y_tr, X_num_te, X_cat_te, y_te = apply_split(
            X_num, X_cat, y, idx_tr, idx_te
        )
        mean, std = fit_numeric_stats(X_num_tr)
        maps, sizes, total_oh = fit_category_maps(X_cat_tr)
        encoding = (mean, std, maps, sizes, total_oh)
        print("Train labels distribution:", np.bincount(y_tr))
        print("Test labels distribution:", np.bincount(y_te))
    else:
        X_num_tr = X_cat_tr = y_tr = X_num_te = X_cat_te = y_te = None
        encoding = None

    encoding = _bcast_pickled(comm, encoding, rank)

    t_prep0 = time.perf_counter()
    local_num, local_cat = _scatter_row_chunks(comm, X_num_tr, X_cat_tr, rank)
    mean, std, maps, sizes, total_oh = encoding
    local_X = transform_chunk(local_num, local_cat, mean, std, maps, sizes, total_oh)
    X_train = _gather_vstack(comm, local_X, rank)

    if rank == 0:
        X_test = transform_full(X_num_te, X_cat_te, encoding)
    else:
        X_test = None

    X_train = _bcast_array(comm, X_train, rank)
    X_test = _bcast_array(comm, X_test, rank)
    y_train = _bcast_1d_int(comm, y_tr, rank)
    y_test = _bcast_1d_int(comm, y_te, rank)
    prep_s = time.perf_counter() - t_prep0

    pairs = list(itertools.product(C_VALUES, GAMMA_VALUES))
    my_jobs = [(pairs[i], i) for i in range(len(pairs)) if i % size == rank]
    t_grid0 = time.perf_counter()
    local_results = []
    for (C, gamma), _idx in my_jobs:
        model = SVM(C=C, gamma=gamma)
        model.train(X_train, y_train)
        acc = model.accuracy(X_test, y_test)
        local_results.append((C, gamma, acc))
    all_results = comm.gather(local_results, root=0)
    grid_s = time.perf_counter() - t_grid0

    if rank == 0:
        flat = [t for sub in all_results for t in sub]
        best = max(flat, key=lambda x: x[2])
        total_s = prep_s + grid_s
        with open("results/parallel_results.txt", "w", encoding="utf-8") as f:
            f.write(f"Best Params: C={best[0]}, gamma={best[1]}\n")
            f.write(f"Accuracy: {best[2]:.4f}\n")
            f.write(f"Preprocess time (MPI): {prep_s:.2f} seconds\n")
            f.write(f"Grid search time (MPI): {grid_s:.2f} seconds\n")
            f.write(f"Total time: {total_s:.2f} seconds\n")
            f.write(f"MPI processes: {size}\n")
        print(f"Best Params: C={best[0]}, gamma={best[1]}")
        print(f"Accuracy: {best[2]:.4f}")
        print(f"Wrote results/parallel_results.txt (preprocess {prep_s:.2f}s, grid {grid_s:.2f}s)")


def run_without_mpi():
    """Graceful fallback when MPI runtime is unavailable on the machine."""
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
    encoding = (mean, std, maps, sizes, total_oh)
    X_train = transform_full(X_num_tr, X_cat_tr, encoding)
    X_test = transform_full(X_num_te, X_cat_te, encoding)
    prep_s = time.perf_counter() - t_prep0

    pairs = list(itertools.product(C_VALUES, GAMMA_VALUES))
    t_grid0 = time.perf_counter()
    results = []
    for C, gamma in pairs:
        model = SVM(C=C, gamma=gamma)
        model.train(X_train, y_tr)
        acc = model.accuracy(X_test, y_te)
        results.append((C, gamma, acc))
    grid_s = time.perf_counter() - t_grid0

    best = max(results, key=lambda x: x[2])
    total_s = prep_s + grid_s
    with open("results/parallel_results.txt", "w", encoding="utf-8") as f:
        f.write(f"Best Params: C={best[0]}, gamma={best[1]}\n")
        f.write(f"Accuracy: {best[2]:.4f}\n")
        f.write(f"Preprocess time (fallback): {prep_s:.2f} seconds\n")
        f.write(f"Grid search time (fallback): {grid_s:.2f} seconds\n")
        f.write(f"Total time: {total_s:.2f} seconds\n")
        f.write("MPI processes: 1 (fallback - no MPI runtime)\n")
    print("MPI runtime not available, ran fallback single-process path.")
    print(f"Best Params: C={best[0]}, gamma={best[1]}")
    print(f"Accuracy: {best[2]:.4f}")
    print(f"Wrote results/parallel_results.txt (fallback preprocess {prep_s:.2f}s, grid {grid_s:.2f}s)")


def main():
    try:
        from mpi4py import MPI
    except Exception:
        run_without_mpi()
        return

    comm = MPI.COMM_WORLD
    run_mpi(comm)


if __name__ == "__main__":
    main()
