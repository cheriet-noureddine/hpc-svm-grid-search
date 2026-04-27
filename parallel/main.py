"""
MPI parallel driver. Run from repository root, e.g.:

  mpiexec -n 4 python parallel/main.py

On Windows, if `mpiexec` is not recognized, install MS-MPI and add its Bin folder
to PATH, or run: .\\scripts\\run-parallel.ps1 -N 4
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PAR = Path(__file__).resolve().parent
ROOT = PAR.parent
for p in (str(ROOT), str(PAR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mpi_pipeline import main


def _inside_mpi_runtime() -> bool:
    """Detect if this process was launched by an MPI runtime."""
    markers = (
        "PMI_RANK",
        "PMI_SIZE",
        "OMPI_COMM_WORLD_RANK",
        "OMPI_COMM_WORLD_SIZE",
        "MPI_LOCALRANKID",
    )
    return any(os.getenv(k) is not None for k in markers)


def _bundled_mpiexec() -> str | None:
    py_dir = Path(sys.executable).resolve().parent
    cand = py_dir / "Library" / "bin" / "mpiexec.exe"
    if cand.exists():
        return str(cand)
    return None


if __name__ == "__main__":
    # If launched directly (not already under MPI), auto-spawn MPI ranks when
    # Intel MPI launcher is available from `impi-rt`.
    spawned = os.getenv("HPC_MPI_SPAWNED") == "1"
    if not spawned and not _inside_mpi_runtime():
        mpiexec = _bundled_mpiexec()
        if mpiexec:
            n = os.getenv("HPC_MPI_PROCS", "4")
            env = os.environ.copy()
            env["HPC_MPI_SPAWNED"] = "1"
            cmd = [
                mpiexec,
                "-n",
                n,
                "-genv",
                "OMP_NUM_THREADS",
                "1",
                "-genv",
                "OPENBLAS_NUM_THREADS",
                "1",
                "-genv",
                "MKL_NUM_THREADS",
                "1",
                sys.executable,
                str(Path(__file__).resolve()),
            ]
            raise SystemExit(subprocess.run(cmd, env=env, check=False).returncode)

    main()
