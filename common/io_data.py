"""Load Adult dataset: numeric matrix, categorical matrix (object), and binary labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common.constants import DATA_PATH


def income_to_label(values) -> np.ndarray:
    """1 if '>50K' appears in the string (handles spacing variants), else 0."""
    return np.array(
        [1 if ">50K" in str(v) else 0 for v in values],
        dtype=np.int64,
    )


def load_adults(csv_path: str | None = None):
    """
    Returns:
        X_num: float64 array (n_samples, n_numeric)
        X_cat: object array (n_samples, n_categorical) — string cell per category column
        y: int64 (n_samples,)
    """
    path = csv_path or DATA_PATH
    df = pd.read_csv(path, header=None, na_values="?").dropna()

    y = income_to_label(df.iloc[:, -1].values)
    X = df.iloc[:, :-1]

    cat_mask = (X.dtypes == "object") | (X.dtypes == "string")
    categorical_cols = X.columns[cat_mask].tolist()
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    X_num = X[numeric_cols].to_numpy(dtype=np.float64)
    if categorical_cols:
        X_cat = X[categorical_cols].astype(str).to_numpy(dtype=object)
    else:
        X_cat = np.empty((len(X), 0), dtype=object)

    return X_num, X_cat, y
