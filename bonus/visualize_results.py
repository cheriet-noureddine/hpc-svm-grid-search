"""
Visualize dataset distribution and run metrics from results/*.txt.

Run from repository root:
  python bonus/visualize_results.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io_data import load_adults
from common.split import apply_split, stratified_indices


def _parse_result_file(path: Path) -> dict[str, float | str]:
    text = path.read_text(encoding="utf-8")
    out: dict[str, float | str] = {}

    m = re.search(r"Best Params:\s*(.+)", text)
    if m:
        out["best_params"] = m.group(1).strip()

    m = re.search(r"Accuracy:\s*([0-9.]+)", text)
    if m:
        out["accuracy"] = float(m.group(1))

    m = re.search(r"Total time:\s*([0-9.]+)\s*seconds", text)
    if m:
        out["total_time"] = float(m.group(1))

    return out


def _save_distribution_plot(out_dir: Path):
    _, _, y = load_adults()
    idx_tr, idx_te = stratified_indices(y)
    _, _, y_tr, _, _, y_te = apply_split(
        np.empty((len(y), 0)), np.empty((len(y), 0), dtype=object), y, idx_tr, idx_te
    )

    train_counts = np.bincount(y_tr, minlength=2)
    test_counts = np.bincount(y_te, minlength=2)
    labels = ["<=50K (0)", ">50K (1)"]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, train_counts, width, label="Train")
    ax.bar(x + width / 2, test_counts, width, label="Test")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Count")
    ax.set_title("Adult Income Label Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "data_distribution.png", dpi=150)
    plt.close(fig)


def _save_result_comparison_plot(out_dir: Path):
    serial = _parse_result_file(ROOT / "results" / "serial_results.txt")
    parallel = _parse_result_file(ROOT / "results" / "parallel_results.txt")

    names = ["Serial", "Parallel"]
    acc = [float(serial.get("accuracy", 0.0)), float(parallel.get("accuracy", 0.0))]
    times = [float(serial.get("total_time", 0.0)), float(parallel.get("total_time", 0.0))]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].bar(names, acc, color=["#4c78a8", "#f58518"])
    axes[0].set_ylim(0, 1)
    axes[0].axhline(0.8, linestyle="--", color="gray", linewidth=1)
    axes[0].set_title("Accuracy Comparison")
    axes[0].set_ylabel("Accuracy")

    axes[1].bar(names, times, color=["#4c78a8", "#f58518"])
    axes[1].set_title("Total Execution Time")
    axes[1].set_ylabel("Seconds")

    fig.suptitle("Serial vs Parallel Results")
    fig.tight_layout()
    fig.savefig(out_dir / "serial_vs_parallel.png", dpi=150)
    plt.close(fig)


def main():
    out_dir = ROOT / "results" / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    _save_distribution_plot(out_dir)
    _save_result_comparison_plot(out_dir)

    print(f"Wrote plots to: {out_dir}")
    print(f"- {out_dir / 'data_distribution.png'}")
    print(f"- {out_dir / 'serial_vs_parallel.png'}")


if __name__ == "__main__":
    main()
