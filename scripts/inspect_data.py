import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("data/LSWMD.pkl")

LEGACY_CLASS_MAP = {
    ("pandas.indexes.numeric", "Int64Index"): pd.Index,
    ("pandas.indexes.numeric", "UInt64Index"): pd.Index,
    ("pandas.indexes.numeric", "Float64Index"): pd.Index,
    ("pandas.core.indexes.numeric", "Int64Index"): pd.Index,
    ("pandas.core.indexes.numeric", "UInt64Index"): pd.Index,
    ("pandas.core.indexes.numeric", "Float64Index"): pd.Index,
    ("pandas.indexes.base", "Index"): pd.Index,
    ("pandas.indexes.range", "RangeIndex"): pd.RangeIndex,
    ("pandas.indexes.multi", "MultiIndex"): pd.MultiIndex,
}


class LegacyPandasUnpickler(pickle.Unpickler):
    """Map legacy pandas.indexes paths and removed index classes to modern pandas."""

    def find_class(self, module, name):
        if (module, name) in LEGACY_CLASS_MAP:
            return LEGACY_CLASS_MAP[(module, name)]
        if module.startswith("pandas.indexes."):
            module = module.replace("pandas.indexes.", "pandas.core.indexes.", 1)
        return super().find_class(module, name)


def load_legacy_pickle(path):
    with open(path, "rb") as f:
        return LegacyPandasUnpickler(f, encoding="latin1").load()


def extract_label(value):
    """Extract a scalar string label from WM-811K nested array entries."""
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        return str(value.flat[0])
    if isinstance(value, (list, tuple)):
        return extract_label(value[0]) if len(value) > 0 else ""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def main():
    if not DATA_PATH.exists():
        print(f"File not found: {DATA_PATH}")
        sys.exit(1)

    try:
        df = load_legacy_pickle(DATA_PATH)
    except Exception as exc:
        print(f"load_legacy_pickle failed: {type(exc).__name__}: {exc}")
        sys.exit(1)

    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print()

    print("Sample raw rows (failureType, lotName, waferMap shape):")
    for idx in df.index[:5]:
        row = df.loc[idx]
        wm = row["waferMap"]
        wm_shape = wm.shape if hasattr(wm, "shape") else type(wm).__name__
        print(
            f"  row {idx}: failureType={row['failureType']!r}, "
            f"lotName={row['lotName']!r}, waferMap.shape={wm_shape}"
        )
    print()

    labels = df["failureType"].map(extract_label)
    labeled = labels[labels != ""]
    print(f"Labeled wafers: {len(labeled)} (unlabeled/empty: {len(df) - len(labeled)})")
    print("Counts per labeled class:")
    for label, count in labeled.value_counts().items():
        print(f"  {label}: {count}")


if __name__ == "__main__":
    main()
