import argparse
import copy
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from sklearn.metrics import classification_report, f1_score, recall_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_baseline import WaferEdgeCNN, to_3ch_binary

DATA_DIR = Path("data/processed")
CAL_CHECKPOINT_PATH = Path("outputs/checkpoints/baseline_calibrated.pt")
ONNX_DIR = Path("outputs/onnx")
ONNX_PATH = ONNX_DIR / "wafer_edge.onnx"
ONNX_CAM_PATH = ONNX_DIR / "wafer_edge_cam.onnx"
METRICS_DIR = Path("outputs/metrics")
PARITY_PATH = METRICS_DIR / "onnx_parity.json"
GALLERY_PATH = METRICS_DIR / "val_cam_gallery.png"


class WaferEdgeCAM(nn.Module):
    """Single-pass Forward-Pass CAM wrapper equivalent to GAP -> Linear head."""

    def __init__(self, base_model: WaferEdgeCNN) -> None:
        super().__init__()
        self.stem = copy.deepcopy(base_model.stem)
        self.stages = copy.deepcopy(base_model.stages)

        fc: nn.Linear = base_model.head
        out_ch, in_ch = fc.weight.shape
        self.cam_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        with torch.no_grad():
            self.cam_conv.weight.copy_(fc.weight.detach().view(out_ch, in_ch, 1, 1))
        self.register_buffer("bias", fc.bias.detach().clone())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.stages(self.stem(x))
        cam = self.cam_conv(feat)
        logits = cam.mean(dim=(2, 3)) + self.bias
        return logits, cam


@torch.no_grad()
def predict_logits_pytorch(
    model: nn.Module,
    val_maps_u8: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Run FP32 inference over val wafer maps and return (N, C) logits."""
    model.eval()
    outputs: list[np.ndarray] = []
    for start in range(0, len(val_maps_u8), batch_size):
        x_u8 = torch.from_numpy(val_maps_u8[start : start + batch_size]).to(device)
        x = to_3ch_binary(x_u8)
        logits = model(x)
        outputs.append(logits.cpu().numpy())
    return np.concatenate(outputs, axis=0)


def compute_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    classes: list[str],
) -> dict:
    y_pred = logits.argmax(axis=1)
    num_classes = len(classes)
    label_ids = list(range(num_classes))

    acc = float((y_true == y_pred).mean())
    macro_f1 = float(f1_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0))
    per_f1 = f1_score(y_true, y_pred, labels=label_ids, average=None, zero_division=0)
    per_rec = recall_score(y_true, y_pred, labels=label_ids, average=None, zero_division=0)

    return {
        "val_acc": acc,
        "val_macro_f1": macro_f1,
        "val_per_class_f1": {name: float(s) for name, s in zip(classes, per_f1)},
        "val_per_class_recall": {name: float(s) for name, s in zip(classes, per_rec)},
        "y_pred": y_pred,
    }


def export_onnx_with_fallback(
    model: nn.Module,
    dummy_input: torch.Tensor,
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict,
) -> int:
    """Export FP32 ONNX model with opset 18, falling back cleanly to opset 17 if needed."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None

    for opset in (18, 17):
        try:
            torch.onnx.export(
                model,
                dummy_input,
                str(out_path),
                export_params=True,
                opset_version=opset,
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
            )
            onnx_model = onnx.load(str(out_path))
            onnx.checker.check_model(onnx_model)
            return opset
        except Exception as exc:
            print(f"ONNX export failed for {out_path.name} with opset {opset}: {exc}")
            last_exc = exc

    assert last_exc is not None
    raise last_exc


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def save_cam_gallery(
    cam_session: ort.InferenceSession,
    val_maps_u8: np.ndarray,
    val_labels: np.ndarray,
    classes: list[str],
    batch_size: int,
    out_path: Path,
) -> list[str]:
    """Build a 3x3 grid with one correctly classified val wafer + CAM overlay per class."""
    found: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    num_classes = len(classes)

    for start in range(0, len(val_maps_u8), batch_size):
        if len(found) == num_classes:
            break
        batch_u8 = val_maps_u8[start : start + batch_size]
        batch_y = val_labels[start : start + batch_size]
        x_np = to_3ch_binary(torch.from_numpy(batch_u8)).numpy()

        logits_ort, cam_ort = cam_session.run(["logits", "cam"], {"input": x_np})
        probs_ort = softmax_np(logits_ort)
        preds_ort = logits_ort.argmax(axis=1)

        for i in range(len(batch_y)):
            cls_id = int(batch_y[i])
            if cls_id in found:
                continue
            if int(preds_ort[i]) == cls_id:
                found[cls_id] = (
                    batch_u8[i],
                    cam_ort[i, cls_id],
                    float(probs_ort[i, cls_id]),
                )

    wafer_cmap = ListedColormap(["#1e1e1e", "#4c9a8b", "#ff595e"])
    fig, axes = plt.subplots(3, 3, figsize=(11, 11))
    missing_classes: list[str] = []

    for cls_id, ax in enumerate(axes.flat):
        cls_name = classes[cls_id]
        if cls_id not in found:
            missing_classes.append(cls_name)
            ax.set_title(f"{cls_name}\n(no correct sample)")
            ax.axis("off")
            continue

        wafer_u8, cam_8x8, prob = found[cls_id]
        cam_t = torch.from_numpy(cam_8x8).unsqueeze(0).unsqueeze(0)
        cam_64 = F.interpolate(
            cam_t, size=(64, 64), mode="bilinear", align_corners=False
        )[0, 0].numpy()

        c_min, c_max = float(cam_64.min()), float(cam_64.max())
        cam_norm = (cam_64 - c_min) / max(c_max - c_min, 1e-8)

        ax.imshow(wafer_u8, cmap=wafer_cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.imshow(cam_norm, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        ax.set_title(f"{cls_name} (p={prob * 100:.1f}%)", fontsize=11)
        ax.axis("off")

    fig.suptitle(
        "Validation Forward-Pass CAM Gallery (ONNX wafer_edge_cam.onnx)",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return missing_classes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bias-fold calibrate WaferEdgeCNN and export FP32 ONNX models."
    )
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints/baseline_best.pt",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu")

    ckpt_path = Path(args.checkpoint)
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_config = ckpt["model_config"]
    label_map = ckpt["label_map"]
    classes = ckpt["classes"]
    num_classes = len(classes)
    label_ids = list(range(num_classes))

    # Load validation split ONLY (never touch test)
    metadata = pd.read_csv(DATA_DIR / "metadata.csv")
    val_idx = np.flatnonzero(metadata["split"].to_numpy() == "val")
    maps = np.load(DATA_DIR / "wafer_maps.npy")
    val_maps_u8 = np.ascontiguousarray(maps[val_idx])
    val_labels = np.ascontiguousarray(metadata["label_id"].to_numpy(dtype=np.int64)[val_idx])
    del maps, metadata
    print(f"Loaded val split only: {len(val_labels)} wafers")

    # 1. Bias-fold calibration
    raw_model = WaferEdgeCNN(**model_config).to(device)
    raw_model.load_state_dict(ckpt["model_state_dict"])
    raw_model.eval()

    print("\nEvaluating raw checkpoint on val...")
    raw_logits = predict_logits_pytorch(raw_model, val_maps_u8, args.batch_size, device)
    raw_metrics = compute_metrics(val_labels, raw_logits, classes)
    print("\nValidation classification report BEFORE calibration:")
    print(
        classification_report(
            val_labels,
            raw_metrics["y_pred"],
            labels=label_ids,
            target_names=classes,
            digits=4,
            zero_division=0,
        )
    )

    cal_model = copy.deepcopy(raw_model).to(device)
    class_weights = torch.tensor(ckpt["class_weights"], dtype=torch.float32, device=device)
    bias_shift = args.tau * torch.log(class_weights)
    with torch.no_grad():
        cal_model.head.bias.sub_(bias_shift)
    cal_model.eval()

    print(f"Applying bias-fold shift (tau={args.tau}): -tau * log(class_weights)")
    cal_logits = predict_logits_pytorch(cal_model, val_maps_u8, args.batch_size, device)
    cal_metrics = compute_metrics(val_labels, cal_logits, classes)
    print("\nValidation classification report AFTER calibration:")
    print(
        classification_report(
            val_labels,
            cal_metrics["y_pred"],
            labels=label_ids,
            target_names=classes,
            digits=4,
            zero_division=0,
        )
    )

    CAL_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": int(ckpt["epoch"]),
            "model_state_dict": {
                k: v.detach().contiguous().float() for k, v in cal_model.state_dict().items()
            },
            "model_config": model_config,
            "label_map": label_map,
            "classes": classes,
            "class_weights": ckpt["class_weights"],
            "tau": float(args.tau),
            "calibration_method": "bayes_prior_log_weight",
            "val_macro_f1": cal_metrics["val_macro_f1"],
            "val_acc": cal_metrics["val_acc"],
            "val_per_class_f1": cal_metrics["val_per_class_f1"],
            "val_per_class_recall": cal_metrics["val_per_class_recall"],
            "raw_val_macro_f1": raw_metrics["val_macro_f1"],
            "raw_val_acc": raw_metrics["val_acc"],
            "args": vars(args),
        },
        CAL_CHECKPOINT_PATH,
    )
    print(f"Saved calibrated checkpoint to {CAL_CHECKPOINT_PATH}")

    # 2. Single-pass CAM wrapper + parity assertion
    cam_model = WaferEdgeCAM(cal_model).to(device)
    cam_model.eval()

    sample_n = min(256, len(val_maps_u8))
    sample_x = to_3ch_binary(torch.from_numpy(val_maps_u8[:sample_n])).to(device)
    with torch.no_grad():
        ref_logits = cal_model(sample_x)
        cam_logits, cam_maps = cam_model(sample_x)

    cam_wrap_diff = float((cam_logits - ref_logits).abs().max().item())
    print(f"\nWaferEdgeCAM vs WaferEdgeCNN max abs logit diff (n={sample_n}): {cam_wrap_diff:.2e}")
    assert cam_wrap_diff < 1e-5, f"WaferEdgeCAM logit mismatch: {cam_wrap_diff}"

    # 3. Export and verify ONNX models
    dummy_input = torch.zeros((1, 3, 64, 64), dtype=torch.float32, device=device)

    opset_cls = export_onnx_with_fallback(
        model=cal_model,
        dummy_input=dummy_input,
        out_path=ONNX_PATH,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    print(f"Exported and validated {ONNX_PATH} (opset {opset_cls})")

    opset_cam = export_onnx_with_fallback(
        model=cam_model,
        dummy_input=dummy_input,
        out_path=ONNX_CAM_PATH,
        input_names=["input"],
        output_names=["logits", "cam"],
        dynamic_axes={
            "input": {0: "batch"},
            "logits": {0: "batch"},
            "cam": {0: "batch"},
        },
    )
    print(f"Exported and validated {ONNX_CAM_PATH} (opset {opset_cam})")

    # Verify wafer_edge.onnx on ALL val wafers
    print(f"\nRunning onnxruntime (CPU) on all {len(val_maps_u8)} val wafers for {ONNX_PATH.name}...")
    cls_session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    ort_logits_list: list[np.ndarray] = []
    for start in range(0, len(val_maps_u8), args.batch_size):
        x_np = to_3ch_binary(torch.from_numpy(val_maps_u8[start : start + args.batch_size])).numpy()
        ort_out = cls_session.run(["logits"], {"input": x_np})[0]
        ort_logits_list.append(ort_out)
    ort_logits = np.concatenate(ort_logits_list, axis=0)

    cls_top1_agree = float((ort_logits.argmax(axis=1) == cal_logits.argmax(axis=1)).mean())
    cls_max_logit_diff = float(np.abs(ort_logits - cal_logits).max())
    print(
        f"  wafer_edge.onnx parity: top-1 agreement={cls_top1_agree:.6f} "
        f"| max abs logit diff={cls_max_logit_diff:.2e}"
    )

    # Verify wafer_edge_cam.onnx on 256-wafer batch
    print(f"Running onnxruntime (CPU) on {sample_n} val wafers for {ONNX_CAM_PATH.name}...")
    cam_session = ort.InferenceSession(str(ONNX_CAM_PATH), providers=["CPUExecutionProvider"])
    ort_cam_logits, ort_cam_maps = cam_session.run(
        ["logits", "cam"], {"input": sample_x.cpu().numpy()}
    )

    pt_cam_logits = cam_logits.cpu().numpy()
    pt_cam_maps = cam_maps.cpu().numpy()
    cam_top1_agree = float((ort_cam_logits.argmax(axis=1) == pt_cam_logits.argmax(axis=1)).mean())
    cam_max_logit_diff = float(np.abs(ort_cam_logits - pt_cam_logits).max())
    cam_max_map_diff = float(np.abs(ort_cam_maps - pt_cam_maps).max())
    print(
        f"  wafer_edge_cam.onnx parity: top-1 agreement={cam_top1_agree:.6f} "
        f"| max abs logit diff={cam_max_logit_diff:.2e} "
        f"| max abs CAM diff={cam_max_map_diff:.2e}"
    )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    parity = {
        "tau": float(args.tau),
        "calibration_method": "bayes_prior_log_weight",
        "val_samples": int(len(val_labels)),
        "raw_val_acc": raw_metrics["val_acc"],
        "raw_val_macro_f1": raw_metrics["val_macro_f1"],
        "calibrated_val_acc": cal_metrics["val_acc"],
        "calibrated_val_macro_f1": cal_metrics["val_macro_f1"],
        "cam_wrapper_max_logit_diff": cam_wrap_diff,
        "wafer_edge_onnx": {
            "path": str(ONNX_PATH),
            "opset": int(opset_cls),
            "samples": int(len(val_labels)),
            "top1_agreement": cls_top1_agree,
            "max_abs_logit_diff": cls_max_logit_diff,
        },
        "wafer_edge_cam_onnx": {
            "path": str(ONNX_CAM_PATH),
            "opset": int(opset_cam),
            "samples": int(sample_n),
            "top1_agreement": cam_top1_agree,
            "max_abs_logit_diff": cam_max_logit_diff,
            "max_abs_cam_diff": cam_max_map_diff,
        },
    }
    with open(PARITY_PATH, "w", encoding="utf-8") as f:
        json.dump(parity, f, indent=2)
    print(f"Saved ONNX parity metrics to {PARITY_PATH}")

    # 4. Visual CAM gallery (3x3 grid using wafer_edge_cam.onnx outputs)
    missing = save_cam_gallery(
        cam_session=cam_session,
        val_maps_u8=val_maps_u8,
        val_labels=val_labels,
        classes=classes,
        batch_size=args.batch_size,
        out_path=GALLERY_PATH,
    )
    if missing:
        print(f"Warning: no correctly classified val sample found for: {missing}")
    print(f"Saved visual CAM gallery to {GALLERY_PATH}")


if __name__ == "__main__":
    main()
