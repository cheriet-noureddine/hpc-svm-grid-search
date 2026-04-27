<#
.SYNOPSIS
  Launch the MPI parallel driver when `mpiexec` is not on PATH (typical on Windows).

.EXAMPLE
  .\scripts\run-parallel.ps1 -N 4
#>
param(
    [int]$N = 4,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"

function Find-MpiExec {
    # Prefer Intel MPI bundled by pip package `impi-rt` (no PATH edits needed).
    try {
        $py = & $Python -c "import sys, pathlib; base = pathlib.Path(sys.executable).resolve().parent; print(str((base / 'Library' / 'bin' / 'mpiexec.exe').resolve()))"
        if ($py -and (Test-Path $py.Trim())) { return $py.Trim() }
    } catch {}

    if ($env:MSMPI_BIN) {
        $cand = Join-Path $env:MSMPI_BIN.TrimEnd('\') "mpiexec.exe"
        if (Test-Path $cand) { return $cand }
    }
    foreach ($dir in @(
        "${env:ProgramFiles}\Microsoft MPI\Bin",
        "${env:ProgramFiles(x86)}\Microsoft MPI\Bin",
        "C:\Program Files\Microsoft MPI\Bin",
        "C:\Program Files (x86)\Microsoft MPI\Bin"
    )) {
        if (-not $dir) { continue }
        $cand = Join-Path $dir "mpiexec.exe"
        if (Test-Path $cand) { return $cand }
    }
    $onPath = Get-Command mpiexec -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }
    return $null
}

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$mpi = Find-MpiExec
if (-not $mpi) {
    Write-Host @"
mpiexec.exe was not found.

Fix (pick one):
  1) Install Microsoft MPI Runtime + SDK, then add to PATH:
     C:\Program Files\Microsoft MPI\Bin
     https://www.microsoft.com/en-us/download/details.aspx?id=57467

  2) Set MSMPI_BIN to that Bin folder, then re-run this script.

  3) Use Intel MPI in the venv (adds mpiexec to Scripts):
     pip install impi-rt
     (see https://mpi4py.readthedocs.io/en/stable/install.html#windows )

After MPI is installed, from repo root:
  mpiexec -n $N $Python parallel/main.py
"@
    Write-Host ""
    Write-Host "Skipping mpiexec: running single-process fallback:"
    Write-Host "  $Python parallel/main.py"
    & $Python parallel/main.py
    exit $LASTEXITCODE
}

Write-Host "Using: $mpi"
# Avoid CPU oversubscription when multiple ranks call numerical kernels.
& $mpi -n $N `
    -genv OMP_NUM_THREADS 1 `
    -genv OPENBLAS_NUM_THREADS 1 `
    -genv MKL_NUM_THREADS 1 `
    $Python parallel/main.py
