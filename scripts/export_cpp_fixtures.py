import json
import struct
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

DATA_DIR = Path("data/processed")
ONNX_CAM_PATH = Path("outputs/onnx/wafer_edge_cam.onnx")
FIXTURE_PATH = Path("cpp/fixtures/test_9wafers.bin")

MAGIC = b"WAF1"
HEIGHT = 64
WIDTH = 64
CAM_H = 8
CAM_W = 8


def to_3ch_binary_np(maps_u8: np.ndarray) -> np.ndarray:
    """Exact NumPy equivalent of train_baseline.to_3ch_binary: (B, H, W) -> (B, 3, H, W) float32."""
    return np.stack((maps_u8 == 0, maps_u8 == 1, maps_u8 == 2), axis=1).astype(np.float32)


def main() -> None:
    if not ONNX_CAM_PATH.exists():
        raise FileNotFoundError(f"Missing ONNX model: {ONNX_CAM_PATH}")

    with open(DATA_DIR / "label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)
    classes = [name for name, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
    num_classes = len(classes)

    metadata = pd.read_csv(DATA_DIR / "metadata.csv")
    test_idx = np.flatnonzero(metadata["split"].to_numpy() == "test")
    maps = np.load(DATA_DIR / "wafer_maps.npy")
    test_maps = np.ascontiguousarray(maps[test_idx], dtype=np.uint8)
    test_labels = np.ascontiguousarray(metadata["label_id"].to_numpy(dtype=np.int32)[test_idx])
    del maps, metadata

    session = ort.InferenceSession(str(ONNX_CAM_PATH), providers=["CPUExecutionProvider"])

    selected_maps: list[np.ndarray] = []
    selected_labels: list[int] = []
    selected_logits: list[np.ndarray] = []
    selected_cams: list[np.ndarray] = []
    selected_test_pos: list[int] = []

    batch_size = 256
    found: dict[int, tuple[int, np.ndarray, np.ndarray, np.ndarray]] = {}

    # Deterministic scan over test split to find the first correctly classified wafer per class
    for start in range(0, len(test_maps), batch_size):
        if len(found) == num_classes:
            break
        batch_u8 = test_maps[start : start + batch_size]
        batch_y = test_labels[start : start + batch_size]
        inp = to_3ch_binary_np(batch_u8)

        logits_ort, cam_ort = session.run(["logits", "cam"], {"input": inp})
        preds = logits_ort.argmax(axis=1)

        for i in range(len(batch_y)):
            cls_id = int(batch_y[i])
            if cls_id in found:
                continue
            if int(preds[i]) == cls_id:
                found[cls_id] = (
                    start + i,
                    batch_u8[i].copy(),
                    logits_ort[i].astype(np.float32, copy=True),
                    cam_ort[i].astype(np.float32, copy=True),
                )

    missing = [classes[c] for c in range(num_classes) if c not in found]
    if missing:
        raise RuntimeError(f"Could not find correctly classified test wafers for: {missing}")

    for cls_id in range(num_classes):
        pos, w_map, logits_i, cam_i = found[cls_id]
        selected_test_pos.append(pos)
        selected_maps.append(w_map)
        selected_labels.append(cls_id)
        selected_logits.append(logits_i)
        selected_cams.append(cam_i)

    arr_maps = np.ascontiguousarray(np.stack(selected_maps, axis=0), dtype="<u1")
    arr_labels = np.ascontiguousarray(np.array(selected_labels, dtype="<i4"))
    arr_logits = np.ascontiguousarray(np.stack(selected_logits, axis=0), dtype="<f4")
    arr_cams = np.ascontiguousarray(np.stack(selected_cams, axis=0), dtype="<f4")

    assert arr_maps.shape == (9, HEIGHT, WIDTH)
    assert arr_labels.shape == (9,)
    assert arr_logits.shape == (9, num_classes)
    assert arr_cams.shape == (9, num_classes, CAM_H, CAM_W)

    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sIIIIII", MAGIC, 9, HEIGHT, WIDTH, num_classes, CAM_H, CAM_W)
    with open(FIXTURE_PATH, "wb") as f:
        f.write(header)
        f.write(arr_maps.tobytes(order="C"))
        f.write(arr_labels.tobytes(order="C"))
        f.write(arr_logits.tobytes(order="C"))
        f.write(arr_cams.tobytes(order="C"))

    print(f"Saved fixture to {FIXTURE_PATH} ({FIXTURE_PATH.stat().st_size:,} bytes)")
    for cls_id, pos in enumerate(selected_test_pos):
        print(f"  [{cls_id}] {classes[cls_id]:<10s} | test_pos={pos}")


if __name__ == "__main__":
    main()
