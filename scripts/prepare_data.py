import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from inspect_data import LegacyPandasUnpickler, extract_label

DATA_PATH = Path("data/LSWMD.pkl")
OUT_DIR = Path("data/processed")
CHECK_DIR = Path("outputs/check")

TARGET_SIZE = 64
CLASSES = [
    "none",
    "Edge-Ring",
    "Edge-Loc",
    "Center",
    "Loc",
    "Scratch",
    "Random",
    "Donut",
    "Near-full",
]
LABEL_TO_ID = {name: i for i, name in enumerate(CLASSES)}


def load_dataset(path: Path) -> pd.DataFrame:
    with open(path, "rb") as f:
        return LegacyPandasUnpickler(f, encoding="latin1").load()


def pad_to_square(wafer_map: np.ndarray) -> np.ndarray:
    """Pad a 2D wafer map symmetrically with 0 (background) to make it square."""
    h, w = wafer_map.shape
    side = max(h, w)
    padded = np.zeros((side, side), dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    padded[y0 : y0 + h, x0 : x0 + w] = wafer_map
    return padded


def resize_nearest(mask: np.ndarray, size: int) -> np.ndarray:
    """Resize a square 2D binary mask using nearest-neighbor sampling."""
    side = mask.shape[0]
    if side == size:
        return mask
    idx = (np.arange(size) * side) // size
    return mask[np.ix_(idx, idx)]


def resize_max_pool(mask: np.ndarray, size: int) -> np.ndarray:
    """Downsample a square 2D binary mask with adaptive max-pooling (side > size)."""
    side = mask.shape[0]
    edges = (np.arange(size + 1) * side) // size
    pooled_rows = np.maximum.reduceat(mask, edges[:-1], axis=0)
    return np.maximum.reduceat(pooled_rows, edges[:-1], axis=1)


def preprocess_wafer(wafer_map: np.ndarray, size: int = TARGET_SIZE) -> np.ndarray:
    """Pad to square, split (0, 1, 2) into 3 binary masks, resize, and recombine."""
    square = pad_to_square(np.asarray(wafer_map, dtype=np.uint8))
    side = square.shape[0]

    # Split (0, 1, 2) into 3 binary masks
    _bg_mask = (square == 0).astype(np.uint8)
    pass_mask = (square == 1).astype(np.uint8)
    defect_mask = (square == 2).astype(np.uint8)

    # Resize each channel
    pass_resized = resize_nearest(pass_mask, size)
    if side > size:
        defect_resized = resize_max_pool(defect_mask, size)
    else:
        defect_resized = resize_nearest(defect_mask, size)

    # Recombine into compact uint8 map with priority 2 > 1 > 0
    out = np.zeros((size, size), dtype=np.uint8)
    out[pass_resized > 0] = 1
    out[defect_resized > 0] = 2
    return out


def stratified_group_kfold(
    labels: np.ndarray, groups: np.ndarray, n_splits: int = 10, seed: int = 42
) -> np.ndarray:
    """Pure-NumPy StratifiedGroupKFold: greedily assign lots to balance all 9 classes."""
    n_classes = len(CLASSES)
    rng = np.random.default_rng(seed)

    # Map unique lot names to integer group IDs and count classes per lot
    unique_lots, group_ids = np.unique(groups, return_inverse=True)
    n_lots = len(unique_lots)

    lot_class_counts = np.zeros((n_lots, n_classes), dtype=np.int64)
    np.add.at(lot_class_counts, (group_ids, labels), 1)

    total_class_counts = lot_class_counts.sum(axis=0).astype(np.float64)
    # Rarity weight: prioritize lots containing rarer defect classes first
    inv_class_freq = 1.0 / np.maximum(total_class_counts, 1.0)
    lot_rarity_score = lot_class_counts @ inv_class_freq
    lot_sizes = lot_class_counts.sum(axis=1)

    # Shuffle first for deterministic tie-breaking, then sort by rarity score desc
    order = rng.permutation(n_lots)
    order = order[np.argsort(-lot_sizes[order], kind="stable")]
    order = order[np.argsort(-lot_rarity_score[order], kind="stable")]

    fold_class_counts = np.zeros((n_splits, n_classes), dtype=np.int64)
    fold_sizes = np.zeros(n_splits, dtype=np.int64)
    lot_to_fold = np.empty(n_lots, dtype=np.int64)

    for lot_idx in order:
        counts = lot_class_counts[lot_idx]
        # Candidate normalized class proportions if this lot is placed in each fold
        best_fold = 0
        best_cost = np.inf
        best_size = np.inf

        for f in range(n_splits):
            fold_class_counts[f] += counts
            # Mean std of class fractions across folds measures imbalance evenly
            fractions = fold_class_counts / np.maximum(total_class_counts, 1.0)
            cost = float(fractions.std(axis=0).mean())
            fold_class_counts[f] -= counts

            if (cost < best_cost - 1e-12) or (
                abs(cost - best_cost) <= 1e-12 and fold_sizes[f] < best_size
            ):
                best_cost = cost
                best_fold = f
                best_size = int(fold_sizes[f])

        lot_to_fold[lot_idx] = best_fold
        fold_class_counts[best_fold] += counts
        fold_sizes[best_fold] += counts.sum()

    sample_folds = lot_to_fold[group_ids]
    splits = np.full(len(labels), "train", dtype=object)
    splits[sample_folds == (n_splits - 2)] = "val"
    splits[sample_folds == (n_splits - 1)] = "test"
    return splits


def assign_splits(labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Assign train (8 folds), val (1 fold), test (1 fold) grouped strictly by lotName."""
    return stratified_group_kfold(labels, groups, n_splits=10, seed=42)


def verify_splits(metadata: pd.DataFrame) -> None:
    """Assert zero lotName overlap and presence of all 9 classes in every split."""
    split_lots = {
        s: set(metadata.loc[metadata["split"] == s, "lot_name"])
        for s in ("train", "val", "test")
    }
    assert split_lots["train"].isdisjoint(split_lots["val"]), "lot_name overlap: train vs val"
    assert split_lots["train"].isdisjoint(split_lots["test"]), "lot_name overlap: train vs test"
    assert split_lots["val"].isdisjoint(split_lots["test"]), "lot_name overlap: val vs test"

    expected_classes = set(CLASSES)
    for s in ("train", "val", "test"):
        present = set(metadata.loc[metadata["split"] == s, "label"].unique())
        missing = expected_classes - present
        assert not missing, f"Split '{s}' is missing classes: {sorted(missing)}"


def save_check_images(raw_maps: list[np.ndarray], processed_maps: np.ndarray, metadata: pd.DataFrame) -> None:
    """Save 10 before-and-after PNGs covering all 9 classes (with 2 Scratch examples)."""
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    cmap = ListedColormap(["#1e1e1e", "#4c9a8b", "#ff595e"])

    selected_specs = [(cls, 1) for cls in CLASSES]
    # Add a second Scratch example
    selected_specs[CLASSES.index("Scratch")] = ("Scratch", 2)

    img_num = 1
    for cls, count in selected_specs:
        cls_indices = metadata.index[metadata["label"] == cls].to_numpy()
        # Prefer larger maps for Scratch so max-pooling preservation is easy to see
        if cls == "Scratch":
            areas = [raw_maps[i].shape[0] * raw_maps[i].shape[1] for i in cls_indices]
            order = np.argsort(areas)[::-1]
            chosen = cls_indices[order[:count]]
        else:
            chosen = cls_indices[:count]

        for idx in chosen:
            raw = raw_maps[idx]
            proc = processed_maps[idx]
            row = metadata.loc[idx]

            fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
            axes[0].imshow(raw, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
            axes[0].set_title(f"Before ({raw.shape[0]}x{raw.shape[1]})")
            axes[0].axis("off")

            axes[1].imshow(proc, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
            axes[1].set_title(f"After ({proc.shape[0]}x{proc.shape[1]})")
            axes[1].axis("off")

            fig.suptitle(
                f"{cls} | {row['lot_name']} | split={row['split']} "
                f"| defects: {(raw == 2).sum()} -> {(proc == 2).sum()}"
            )
            fig.tight_layout()
            out_path = CHECK_DIR / f"{img_num:02d}_{cls.lower().replace('-', '_')}.png"
            fig.savefig(out_path, dpi=120)
            plt.close(fig)
            img_num += 1


def main() -> None:
    if not DATA_PATH.exists():
        print(f"Dataset not found: {DATA_PATH}")
        sys.exit(1)

    print(f"Loading {DATA_PATH}...")
    df = load_dataset(DATA_PATH)

    labels_all = df["failureType"].map(extract_label)
    valid_mask = labels_all.isin(LABEL_TO_ID)
    df = df.loc[valid_mask].reset_index(drop=True)
    labels = labels_all.loc[valid_mask].reset_index(drop=True)
    lot_names = df["lotName"].map(lambda v: str(v).strip())

    print(f"Kept {len(df)} labeled rows across {labels.nunique()} classes.")

    n = len(df)
    raw_maps = df["waferMap"].tolist()
    processed = np.empty((n, TARGET_SIZE, TARGET_SIZE), dtype=np.uint8)
    orig_h = np.empty(n, dtype=np.int32)
    orig_w = np.empty(n, dtype=np.int32)

    print(f"Preprocessing wafer maps to {TARGET_SIZE}x{TARGET_SIZE}...")
    for i, wm in enumerate(raw_maps):
        arr = np.asarray(wm, dtype=np.uint8)
        orig_h[i], orig_w[i] = arr.shape
        processed[i] = preprocess_wafer(arr, TARGET_SIZE)

    label_ids = labels.map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    print("Splitting with pure-NumPy stratified group 10-fold (grouped by lotName, seed=42)...")
    splits = assign_splits(label_ids, lot_names.to_numpy())

    metadata = pd.DataFrame(
        {
            "lot_name": lot_names.to_numpy(),
            "label": labels.to_numpy(),
            "label_id": label_ids,
            "orig_h": orig_h,
            "orig_w": orig_w,
            "split": splits,
        }
    )

    verify_splits(metadata)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "wafer_maps.npy", processed)
    metadata.to_csv(OUT_DIR / "metadata.csv", index=False)
    with open(OUT_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(LABEL_TO_ID, f, indent=2)

    print(f"Saved {OUT_DIR / 'wafer_maps.npy'} with shape {processed.shape}, dtype={processed.dtype}")
    print(f"Saved {OUT_DIR / 'metadata.csv'} ({len(metadata)} rows)")
    print(f"Saved {OUT_DIR / 'label_map.json'}")
    print()

    table = pd.crosstab(metadata["label"], metadata["split"]).reindex(
        index=CLASSES, columns=["train", "val", "test"], fill_value=0
    )
    table["total"] = table.sum(axis=1)
    table.loc["TOTAL"] = table.sum(axis=0)
    print("Per-class split counts:")
    print(table.to_string())
    print()

    print("Unique lots per split:")
    for s in ("train", "val", "test"):
        n_lots = metadata.loc[metadata["split"] == s, "lot_name"].nunique()
        print(f"  {s}: {n_lots} lots")
    print("Assertions passed: zero lotName overlap and all 9 classes in every split.")

    save_check_images(raw_maps, processed, metadata)
    print(f"Saved 10 before-and-after images to {CHECK_DIR}")


if __name__ == "__main__":
    main()
