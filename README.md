<p align="center"><img src="docs/banner.svg" alt="hpc-svm-grid-search" width="100%"></p>

# hpc-svm-grid-search

Serial and **MPI** (mpi4py) implementations of an SVM `(C, γ)` grid search on the **Adult Income** dataset. Both share the same stratified split and manual one-hot preprocessing, so their results are statistically comparable.

## Results

![Serial vs parallel](results/plots/serial_vs_parallel.png)

![Data distribution](results/plots/data_distribution.png)

## Details

Serial and MPI Python drivers share the **same stratified train/test split** (`common/split.py`) and the **same manual one-hot preprocessing** (`common/preprocess.py`, no `sklearn.preprocessing`). That keeps results **statistically comparable** between baselines.

## Layout

- `common/` — loaders, stratified indices, manual encoding (shared contract).
- `serial/` — sequential preprocessing and grid search (**no** parallel constructs).
- `parallel/` — **MPI** (`mpi4py`): `Scatter`/`Gather` over training rows for preprocessing, then `(C, γ)` jobs partitioned across ranks.
- `data/` — dataset.
- `results/` — `serial_results.txt`, `parallel_results.txt`.

The `Makefile` builds optional **C++** targets with **OpenMP** for the grid path (`-fopenmp` on `svm_parallel`). Those binaries are separate from the Python MPI workflow; use them only if you add the corresponding `.cpp` sources.

## Setup

```bash
pip install -r requirements.txt
```

**MPI on Windows:** `mpi4py` needs an MPI runtime on your machine.

1. **Microsoft MPI** — install [MS-MPI](https://www.microsoft.com/en-us/download/details.aspx?id=57467) (Runtime + SDK). Then either:
   - add `C:\Program Files\Microsoft MPI\Bin` to your user **PATH**, **or**
   - set environment variable `MSMPI_BIN` to that `Bin` folder.
2. **Intel MPI (pip)** — optional: `pip install impi-rt` can supply `mpiexec` inside the environment (see [mpi4py Windows install](https://mpi4py.readthedocs.io/en/stable/install.html#windows)).

If PowerShell says `mpiexec` is not recognized, `mpiexec` is simply not on `PATH`; use the launcher below or call it by full path.

## Run (from repository root)

**Serial baseline**

```bash
python serial/main.py
```

**MPI parallel** (replace `4` with your process count)

```bash
mpiexec -n 4 python parallel/main.py
```

**Windows — when `mpiexec` is not found:** from the repo root, use the helper (searches common MS-MPI install paths and `MSMPI_BIN`):

```powershell
.\scripts\run-parallel.ps1 -N 4
```

Or call the launcher explicitly:

```powershell
& "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 4 python parallel/main.py
```

On MS-MPI, `-n` is equivalent to `/np`.

Do **not** run `python parallel/main.py` without an MPI launcher unless you intentionally want a single MPI rank (still valid, but not parallel).

## Notes

- **Framework:** Python parallel path uses **MPI** (distributed memory) explicitly: row chunks for preprocessing, then grid-point ownership `job_index % size == rank`.
- **OpenMP:** use the C++ `Makefile` targets if you add OpenMP C++ sources; Python serial code stays free of OpenMP pragmas.
- **SVM:** both drivers still use `sklearn.svm.SVC` inside `serial/svm.py` and `parallel/svm.py` (training only); preprocessing is **not** delegated to `OneHotEncoder`.

## Bonus

- **GPU (CUDA) implementation:** `bonus/gpu_main.py`
  - Uses RAPIDS cuML SVC on CUDA GPUs.
  - Output file: `results/gpu_results.txt`
  - Run: `python bonus/gpu_main.py`
- **Visualizations:** `bonus/visualize_results.py`
  - Reads `results/serial_results.txt` and `results/parallel_results.txt`
  - Saves PNGs to `results/plots/`
  - Run: `python bonus/visualize_results.py`

## Author

**Noureddine Cheriet**, AI master's student and AI mentor/instructor in Algiers.
[GitHub](https://github.com/cheriet-noureddine) · [LinkedIn](https://www.linkedin.com/in/c-noureddine-184968311/)
