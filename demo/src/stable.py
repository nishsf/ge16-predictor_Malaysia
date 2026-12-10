"""Save results only when they really change, so that a rerun of the same analysis leaves the files alone.

Models that run on several processor cores add numbers in a different order each time, which moves the 14th digit or so.
"""
from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pandas as pd

TOLERANCE = 1e-9  # reruns differ by about 1e-13; nothing in the app shows more than a few decimals


def same_value(a, b) -> bool:
    """Equal, allowing rounding noise in numbers. Looks inside dictionaries and lists."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same_value, a, b))
    if isinstance(a, float) or isinstance(b, float):
        try:
            return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=TOLERANCE, abs_tol=TOLERANCE)
        except TypeError:
            return False
    return type(a) is type(b) and a == b


def same_table(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Same columns, rows, gaps and values, allowing rounding noise in decimals."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        x, y = a[c], b[c]
        if x.dtype != y.dtype or not np.array_equal(x.isna(), y.isna()):
            return False
        if pd.api.types.is_float_dtype(x):
            if not np.allclose(x, y, rtol=TOLERANCE, atol=TOLERANCE, equal_nan=True):
                return False
        elif not x.dropna().reset_index(drop=True).equals(y.dropna().reset_index(drop=True)):
            return False
    return True


def save_table(d: pd.DataFrame, path: Path) -> bool:
    """Write a table as CSV or Parquet unless the stored one already says the same. Returns whether it wrote."""
    path = Path(path)
    parquet = path.suffix == ".parquet"
    if path.exists():
        # Pass the new table through the same format first, so that column types are compared like for like.
        buf = io.BytesIO()
        d.to_parquet(buf, index=False) if parquet else d.to_csv(buf, index=False)
        buf.seek(0)
        read = pd.read_parquet if parquet else pd.read_csv
        try:
            if same_table(read(path), read(buf)):
                return False
        except Exception:  # the stored file is damaged or unreadable, so replace it
            pass
    d.to_parquet(path, index=False) if parquet else d.to_csv(path, index=False)
    return True
