import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorrt as trt
import torch
import torch.nn.functional as F
from matplotlib import gridspec
from matplotlib.colors import ListedColormap
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_e2e_and_visuals import SharedTRTRunner, softmax_np
from train_baseline import WaferEdgeCNN, to_3ch_binary

DATA_DIR = Path("data/processed")
CKPT_RAW = Path("outputs/checkpoints/baseline_best.pt")
CKPT_CAL = Path("outputs/checkpoints/baseline_calibrated.pt")
ENGINE_CLS_FP16 = Path("outputs/trt/wafer_edge_fp16.engine")
ENGINE_CAM_FP16 = Path("outputs/trt/wafer_edge_cam_fp16.engine")

METRICS_DIR = Path("outputs/metrics")
TEST_RESULTS_PATH = METRICS_DIR / "test_results.json"
TEST_CM_PATH = METRICS_DIR / "test_cm.png"
TEST_ERRORS_PATH = METRICS_DIR / "test_errors.png"
SPC_CHART_PATH = METRICS_DIR / "spc_drift_monitor.png"
SPC_REPORT_PATH = METRICS_DIR / "spc_report.json"


@torch.no_grad()
def predict_pytorch_logits(
    ckpt_path: Path,
    maps_gpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, list[str]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = WaferEdgeCNN(**ckpt["model_config"]).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    chunks: list[np.ndarray] = []
    for start in range(0, maps_gpu.shape[0], batch_size):
        x = to_3ch_binary(maps_gpu[start : start + batch_size])
        logits = model(x).float().cpu().numpy()
        assert np.isfinite(logits).all(), f"NaN/Inf in logits from {ckpt_path.name}"
        chunks.append(logits)

    return np.concatenate(chunks, axis=0), ckpt["classes"]


def run_trt_predict(
    runner: SharedTRTRunner,
    maps_gpu: torch.Tensor,
    batch_size: int = 256,
    collect_cam: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    n = maps_gpu.shape[0]
    logits_list: list[np.ndarray] = []
    cam_list: list[np.ndarray] = []
    buf_cache: dict[int, dict[str, torch.Tensor]] = {}

    with torch.cuda.stream(runner.stream):
        for start in range(0, n, batch_size):
            x_u8 = maps_gpu[start : start + batch_size]
            bs = x_u8.shape[0]
            x = to_3ch_binary(x_u8).to(runner.input_dtype).contiguous()
            if bs not in buf_cache:
                buf_cache[bs] = runner.allocate_outputs(bs)
            outputs = buf_cache[bs]

            runner.run_preallocated(x, outputs)
            runner.stream.synchronize()

            logits_np = outputs["logits"].float().cpu().numpy()
            assert np.isfinite(logits_np).all(), f"NaN/Inf in logits from {runner.engine_path.name}"
            logits_list.append(logits_np)

            if collect_cam and "cam" in outputs:
                cam_np = outputs["cam"].float().cpu().numpy()
                assert np.isfinite(cam_np).all(), f"NaN/Inf in CAM from {runner.engine_path.name}"
                cam_list.append(cam_np)

    logits_all = np.concatenate(logits_list, axis=0)
    cams_all = np.concatenate(cam_list, axis=0) if cam_list else None
    return logits_all, cams_all


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    num_classes: int,
    n_bins: int = 15,
) -> dict:
    eps = 1e-12
    p_clipped = np.clip(probs, eps, 1.0)
    n = len(y_true)

    # NLL (cross-entropy)
    nll = float(-np.mean(np.log(p_clipped[np.arange(n), y_true])))

    # Multi-class Brier score
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probs.astype(np.float64) - one_hot) ** 2, axis=1)))

    # Expected Calibration Error (15 equal-width bins)
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == 0:
            mask = (conf >= bin_edges[i]) & (conf <= bin_edges[i + 1])
        else:
            mask = (conf > bin_edges[i]) & (conf <= bin_edges[i + 1])
        if not mask.any():
            continue
        bin_acc = float(correct[mask].mean())
        bin_conf = float(conf[mask].mean())
        ece += (float(mask.sum()) / n) * abs(bin_acc - bin_conf)

    return {"nll": nll, "brier_score": brier, "ece_15bins": float(ece)}


def compute_eval_summary(
    name: str,
    y_true: np.ndarray,
    logits: np.ndarray,
    num_classes: int,
    ref_logits: np.ndarray | None = None,
) -> dict:
    label_ids = list(range(num_classes))
    preds = logits.argmax(axis=1)
    probs = softmax_np(logits)

    acc = float((preds == y_true).mean())
    macro_p = float(precision_score(y_true, preds, labels=label_ids, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, preds, labels=label_ids, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, preds, labels=label_ids, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, preds, labels=label_ids, average="weighted", zero_division=0))
    none_fp = int(((y_true == 0) & (preds != 0)).sum())

    entry: dict = {
        "name": name,
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "none_fp_count": none_fp,
        "calibration": compute_calibration_metrics(y_true, probs, num_classes, n_bins=15),
    }
    if ref_logits is not None:
        entry["top1_agreement_vs_cal_fp32"] = float((preds == ref_logits.argmax(axis=1)).mean())
        entry["max_abs_logit_diff_vs_cal_fp32"] = float(np.abs(logits - ref_logits).max())
    return entry


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1))

    fig, ax = plt.subplots(figsize=(9.6, 8.2))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-normalized recall")

    n = len(classes)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=40, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Test Confusion Matrix — TensorRT FP16 (wafer_edge_fp16.engine)")

    for i in range(n):
        for j in range(n):
            pct = cm_norm[i, j] * 100.0
            raw = cm[i, j]
            color = "white" if cm_norm[i, j] >= 0.55 else "black"
            ax.text(
                j,
                i,
                f"{pct:.1f}%\n({raw})",
                ha="center",
                va="center",
                fontsize=7.5,
                color=color,
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved test confusion matrix to {out_path}")


def diagnose_center_cam(
    cam_runner: SharedTRTRunner,
    val_maps_gpu: torch.Tensor,
    val_maps_u8: np.ndarray,
    val_labels: np.ndarray,
    center_id: int,
) -> dict:
    """Read-only Center CAM ring diagnostic on correctly classified VAL Center wafers."""
    logits, cams = run_trt_predict(cam_runner, val_maps_gpu, batch_size=256, collect_cam=True)
    assert cams is not None
    preds = logits.argmax(axis=1)

    idx = np.flatnonzero((val_labels == center_id) & (preds == center_id))
    defect_means: list[float] = []
    pass_means: list[float] = []
    inner_peak_count = 0
    outer_peak_count = 0

    for i in idx:
        w = val_maps_u8[i]
        wafer_mask = w > 0
        defect_mask = w == 2
        pass_mask = w == 1
        if not defect_mask.any() or not pass_mask.any():
            continue

        cam_8 = cams[i, center_id]
        cam_64 = F.interpolate(
            torch.from_numpy(cam_8).unsqueeze(0).unsqueeze(0),
            size=(64, 64),
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()

        defect_means.append(float(cam_64[defect_mask].mean()))
        pass_means.append(float(cam_64[pass_mask].mean()))

        ys, xs = np.nonzero(wafer_mask)
        cy, cx = float(ys.mean()), float(xs.mean())
        radius = float(np.hypot(ys - cy, xs - cx).max())

        masked_cam = np.where(wafer_mask, cam_64, -np.inf)
        py, px = np.unravel_index(int(np.argmax(masked_cam)), masked_cam.shape)
        peak_r = float(np.hypot(py - cy, px - cx))
        if peak_r <= 0.4 * radius:
            inner_peak_count += 1
        else:
            outer_peak_count += 1

    total = max(inner_peak_count + outer_peak_count, 1)
    res = {
        "split": "val",
        "num_correct_center_wafers": int(len(idx)),
        "num_analyzed": int(inner_peak_count + outer_peak_count),
        "mean_cam_on_defect_px": float(np.mean(defect_means)) if defect_means else None,
        "mean_cam_on_passing_px": float(np.mean(pass_means)) if pass_means else None,
        "inner_peak_count_r_le_0.4R": int(inner_peak_count),
        "outer_peak_count_r_gt_0.4R": int(outer_peak_count),
        "inner_peak_fraction": float(inner_peak_count / total),
        "outer_peak_fraction": float(outer_peak_count / total),
    }

    print("\n=== Diagnostic: Val Center CAM Ring Check (read-only) ===")
    print(f"  Correct val Center wafers analyzed : {res['num_analyzed']} / {res['num_correct_center_wafers']}")
    print(f"  Mean CAM score on defect dies (2)  : {res['mean_cam_on_defect_px']:.4f}")
    print(f"  Mean CAM score on passing dies (1) : {res['mean_cam_on_passing_px']:.4f}")
    print(f"  CAM peak in inner radius (r<=0.4R) : {res['inner_peak_fraction'] * 100:.1f}% ({inner_peak_count})")
    print(f"  CAM peak in outer zone   (r> 0.4R) : {res['outer_peak_fraction'] * 100:.1f}% ({outer_peak_count})")
    return res


def save_error_gallery(
    test_maps_u8: np.ndarray,
    test_labels: np.ndarray,
    logits: np.ndarray,
    cams: np.ndarray,
    classes: list[str],
    out_path: Path,
) -> list[dict]:
    probs = softmax_np(logits)
    preds = logits.argmax(axis=1)
    pred_probs = probs[np.arange(len(preds)), preds]

    err_idx = np.flatnonzero(preds != test_labels)
    order = err_idx[np.argsort(-pred_probs[err_idx])][:9]

    dark_slate = "#1c222b"
    wafer_cmap = ListedColormap([dark_slate, "#b8c2cc", "#ff8c2a"])
    inferno = plt.get_cmap("inferno")
    bg_rgba = np.array([28 / 255.0, 34 / 255.0, 43 / 255.0, 1.0], dtype=np.float32)

    bg_fig = "#12161c"
    fg = "#eceff4"
    fig = plt.figure(figsize=(14.5, 11.2), facecolor=bg_fig)
    outer = gridspec.GridSpec(3, 3, wspace=0.14, hspace=0.26, left=0.02, right=0.98, top=0.91, bottom=0.03)

    summary: list[dict] = []
    for k, idx in enumerate(order):
        t_id = int(test_labels[idx])
        p_id = int(preds[idx])
        prob = float(pred_probs[idx])
        wafer_u8 = test_maps_u8[idx]
        wafer_mask = wafer_u8 > 0

        cam_64 = F.interpolate(
            torch.from_numpy(cams[idx, p_id]).unsqueeze(0).unsqueeze(0),
            size=(64, 64),
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()

        masked_vals = cam_64[wafer_mask]
        c_min, c_max = float(masked_vals.min()), float(masked_vals.max())
        cam_norm = np.zeros_like(cam_64, dtype=np.float32)
        cam_norm[wafer_mask] = (masked_vals - c_min) / max(c_max - c_min, 1e-8)

        heat_rgba = inferno(cam_norm)
        heat_rgba[~wafer_mask] = bg_rgba

        inner = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[k], wspace=0.04)
        ax_left = fig.add_subplot(inner[0])
        ax_right = fig.add_subplot(inner[1])
        for ax in (ax_left, ax_right):
            ax.set_facecolor(dark_slate)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#2e3542")
                sp.set_linewidth(0.8)

        ax_left.imshow(wafer_u8, cmap=wafer_cmap, vmin=0, vmax=2, interpolation="nearest")
        ax_right.imshow(heat_rgba, interpolation="nearest")
        ax_right.contour(wafer_mask.astype(np.float32), levels=[0.5], colors=["#dce4ec"], linewidths=0.7, alpha=0.45)
        if (wafer_u8 == 2).any():
            ax_right.contour(
                (wafer_u8 == 2).astype(np.float32),
                levels=[0.5],
                colors=["#ffffff"],
                linewidths=0.65,
                alpha=0.45,
            )

        left_pos = ax_left.get_position()
        right_pos = ax_right.get_position()
        cx = 0.5 * (left_pos.x0 + right_pos.x1)
        fig.text(
            cx,
            left_pos.y1 + 0.008,
            f"{classes[t_id]} → {classes[p_id]}  |  p={prob * 100:.1f}%",
            ha="center",
            va="bottom",
            color=fg,
            fontsize=10.2,
            fontweight="bold",
        )
        summary.append(
            {
                "test_idx": int(idx),
                "true_label": classes[t_id],
                "pred_label": classes[p_id],
                "pred_prob": prob,
            }
        )

    fig.suptitle(
        "Test Failure-Mode Gallery: Top-9 Highest-Confidence Misclassifications (wafer_edge_cam_fp16.engine)",
        color=fg,
        fontsize=13.2,
        fontweight="bold",
        y=0.965,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)
    print(f"Saved test error gallery to {out_path}")
    return summary


def run_ewma(values: np.ndarray, p_bar: float, n_ref: float, lam: float = 0.3, L: float = 3.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_len = len(values)
    z = np.empty(t_len, dtype=np.float64)
    ucl = np.empty(t_len, dtype=np.float64)
    lcl = np.empty(t_len, dtype=np.float64)
    base_var = p_bar * (1.0 - p_bar) / max(n_ref, 1.0)

    prev = p_bar
    for i in range(t_len):
        t = i + 1
        prev = lam * values[i] + (1.0 - lam) * prev
        z[i] = prev
        sigma = np.sqrt(base_var * (lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2 * t)))
        ucl[i] = min(1.0, p_bar + L * sigma)
        lcl[i] = max(0.0, p_bar - L * sigma)
    return z, ucl, lcl


def build_spc_monitor(
    meta_test: pd.DataFrame,
    val_probs: np.ndarray,
    test_probs: np.ndarray,
    classes: list[str],
    chart_path: Path,
    report_path: Path,
) -> dict:
    # Determine real lot column vs synthetic fallback
    lot_col = None
    for candidate in ("lot_name", "lotName"):
        if candidate in meta_test.columns:
            lot_col = candidate
            break

    use_real_lots = False
    if lot_col is not None:
        unique_lots = meta_test[lot_col].nunique()
        if unique_lots >= 20:
            use_real_lots = True

    if use_real_lots and lot_col is not None:
        lot_series = meta_test[lot_col].astype(str).to_numpy()
        grouping_mode = f"real_{lot_col}"
    else:
        lot_size_syn = 200
        lot_series = np.array([f"syn_lot_{i // lot_size_syn:04d}" for i in range(len(meta_test))])
        grouping_mode = "synthetic_seq_200"

    # Baseline parameters estimated strictly from VAL calibrated posteriors
    val_defect_prob = 1.0 - val_probs[:, 0]
    p_bar = float(val_defect_prob.mean())
    cls_idx = {name: i for i, name in enumerate(classes)}
    val_class_rates = {
        c: float(val_probs[:, cls_idx[c]].mean()) for c in ("Edge-Ring", "Scratch", "Loc")
    }

    # Aggregate test lots deterministically
    lot_df = pd.DataFrame(
        {
            "lot_id": lot_series,
            "p_defect": 1.0 - test_probs[:, 0],
            "p_edge_ring": test_probs[:, cls_idx["Edge-Ring"]],
            "p_scratch": test_probs[:, cls_idx["Scratch"]],
            "p_loc": test_probs[:, cls_idx["Loc"]],
        }
    )
    grouped = (
        lot_df.groupby("lot_id", sort=True)
        .agg(
            n=("p_defect", "size"),
            defect_rate=("p_defect", "mean"),
            edge_ring_rate=("p_edge_ring", "mean"),
            scratch_rate=("p_scratch", "mean"),
            loc_rate=("p_loc", "mean"),
        )
        .reset_index()
    )

    n_lots = len(grouped)
    sizes = grouped["n"].to_numpy(dtype=np.float64)
    rates = grouped["defect_rate"].to_numpy(dtype=np.float64)
    n_ref = float(np.median(sizes))

    # p-chart limits (per-lot binomial 3-sigma)
    p_sigma = np.sqrt(p_bar * (1.0 - p_bar) / np.maximum(sizes, 1.0))
    p_ucl = np.minimum(1.0, p_bar + 3.0 * p_sigma)
    p_lcl = np.maximum(0.0, p_bar - 3.0 * p_sigma)

    lam, L = 0.3, 3.0
    ewma_z, ewma_ucl, ewma_lcl = run_ewma(rates, p_bar, n_ref=n_ref, lam=lam, L=L)

    p_far = float((rates > p_ucl).mean())
    ewma_far = float((ewma_z > ewma_ucl).mean())

    # Controlled excursion simulation (+5% and +10% Edge-Ring / Scratch shift)
    base_len = min(40, n_lots)
    sim_n_lots = base_len + 40
    rng = np.random.default_rng(42)
    sim_base = rates[:base_len].copy()
    sim_sizes = sizes[:base_len].copy()
    # Sample realistic tail baseline rates around p_bar for the two 20-lot shift windows
    tail_idx = rng.integers(0, n_lots, size=40)
    sim_rates = np.concatenate([sim_base, rates[tail_idx]])
    sim_sizes = np.concatenate([sim_sizes, sizes[tail_idx]])

    shift_start_5 = base_len
    shift_start_10 = base_len + 20
    sim_rates[shift_start_5:shift_start_10] = np.clip(
        sim_rates[shift_start_5:shift_start_10] + 0.05, 0.0, 1.0
    )
    sim_rates[shift_start_10:] = np.clip(
        sim_rates[shift_start_10:] + 0.10, 0.0, 1.0
    )

    sim_p_sigma = np.sqrt(p_bar * (1.0 - p_bar) / np.maximum(sim_sizes, 1.0))
    sim_p_ucl = np.minimum(1.0, p_bar + 3.0 * sim_p_sigma)
    sim_z, sim_ewma_ucl, sim_ewma_lcl = run_ewma(sim_rates, p_bar, n_ref=n_ref, lam=lam, L=L)

    def first_lag(alerts: np.ndarray, start_idx: int) -> int | None:
        hits = np.flatnonzero(alerts[start_idx:])
        return int(hits[0] + 1) if len(hits) > 0 else None

    p_alerts = sim_rates > sim_p_ucl
    ewma_alerts = sim_z > sim_ewma_ucl
    lag_ewma_5 = first_lag(ewma_alerts, shift_start_5)
    lag_ewma_10 = first_lag(ewma_alerts, shift_start_10)
    lag_p_5 = first_lag(p_alerts, shift_start_5)
    lag_p_10 = first_lag(p_alerts, shift_start_10)

    # 2-panel dark SPC figure
    bg_fig = "#16191f"
    bg_ax = "#1f242d"
    fg = "#eceff4"
    grid_c = "#2e3542"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.2, 8.2), facecolor=bg_fig)
    for ax in (ax1, ax2):
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=fg, labelsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#434c5e")
        ax.grid(axis="y", color=grid_c, linestyle="--", linewidth=0.7, alpha=0.8)

    # Show first 120 lots on top panel for readability while reporting full-test stats
    show_n = min(120, n_lots)
    xs1 = np.arange(1, show_n + 1)
    ax1.plot(xs1, rates[:show_n] * 100, color="#6c8ead", alpha=0.55, linewidth=1.0, label="Lot defect rate (1 - P(none))")
    ax1.plot(xs1, ewma_z[:show_n] * 100, color="#2ec4b6", linewidth=2.0, label="EWMA (λ=0.3)")
    ax1.axhline(p_bar * 100, color="#eceff4", linestyle=":", linewidth=1.2, label=f"Val baseline p̄ = {p_bar * 100:.2f}%")
    ax1.plot(xs1, ewma_ucl[:show_n] * 100, color="#ff9f1c", linestyle="--", linewidth=1.4, label="EWMA UCL (L=3.0)")
    ax1.plot(xs1, p_ucl[:show_n] * 100, color="#e63946", linestyle="-.", linewidth=1.0, alpha=0.75, label="p-chart UCL (+3σ)")
    ax1.set_title(
        f"Baseline Test Lots ({grouping_mode}, showing {show_n}/{n_lots} lots)  |  "
        f"Full-test false-alarm rate: p-chart={p_far * 100:.2f}%, EWMA={ewma_far * 100:.2f}%",
        color=fg,
        fontsize=11,
        pad=8,
    )
    ax1.set_ylabel("Defect rate (%)", color=fg, fontsize=10)
    ax1.legend(loc="upper right", facecolor="#16191f", edgecolor="#434c5e", labelcolor=fg, fontsize=8.5, ncol=3)

    # Bottom panel: excursion simulation
    xs2 = np.arange(1, sim_n_lots + 1)
    ax2.axvspan(shift_start_5 + 0.5, shift_start_10 + 0.5, color="#ff9f1c", alpha=0.10, label="+5% shift window")
    ax2.axvspan(shift_start_10 + 0.5, sim_n_lots + 0.5, color="#e63946", alpha=0.12, label="+10% shift window")
    ax2.plot(xs2, sim_rates * 100, color="#6c8ead", alpha=0.55, linewidth=1.0, marker="o", markersize=3, label="Simulated lot rate")
    ax2.plot(xs2, sim_z * 100, color="#2ec4b6", linewidth=2.2, label="EWMA (λ=0.3)")
    ax2.axhline(p_bar * 100, color="#eceff4", linestyle=":", linewidth=1.2)
    ax2.plot(xs2, sim_ewma_ucl * 100, color="#ff9f1c", linestyle="--", linewidth=1.5, label="EWMA UCL (val-derived)")
    alert_x = xs2[ewma_alerts]
    alert_y = sim_z[ewma_alerts] * 100
    if len(alert_x) > 0:
        ax2.scatter(alert_x, alert_y, color="#e63946", s=34, zorder=5, label="EWMA alert")
    ax2.set_title(
        f"Controlled Edge-Ring / Scratch Excursion Simulation  |  "
        f"EWMA lag: +5% → {lag_ewma_5} lots, +10% → {lag_ewma_10} lots  |  "
        f"p-chart lag: +5% → {lag_p_5} lots, +10% → {lag_p_10} lots",
        color=fg,
        fontsize=11,
        pad=8,
    )
    ax2.set_xlabel("Lot sequence index", color=fg, fontsize=10)
    ax2.set_ylabel("Defect rate (%)", color=fg, fontsize=10)
    ax2.legend(loc="upper left", facecolor="#16191f", edgecolor="#434c5e", labelcolor=fg, fontsize=8.5, ncol=3)

    fig.suptitle(
        "SPC Lot-Level Defect-Rate Drift Monitor  |  Calibrated TensorRT FP16 Posteriors",
        color=fg,
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)
    print(f"Saved SPC drift monitor chart to {chart_path}")

    report = {
        "lot_grouping_mode": grouping_mode,
        "num_test_lots": int(n_lots),
        "lot_size_stats": {
            "min": int(sizes.min()),
            "median": float(np.median(sizes)),
            "mean": float(sizes.mean()),
            "max": int(sizes.max()),
            "n_ref_for_ewma": n_ref,
        },
        "val_baseline": {
            "p_bar_defect_rate": p_bar,
            "class_rates": val_class_rates,
        },
        "test_observed_mean_rates": {
            "defect_rate": float(lot_df["p_defect"].mean()),
            "Edge-Ring": float(lot_df["p_edge_ring"].mean()),
            "Scratch": float(lot_df["p_scratch"].mean()),
            "Loc": float(lot_df["p_loc"].mean()),
        },
        "ewma_params": {"lambda": lam, "L": L},
        "baseline_false_alarm_rate": {
            "p_chart_above_ucl": p_far,
            "ewma_above_ucl": ewma_far,
        },
        "excursion_simulation": {
            "baseline_lots": int(base_len),
            "shift_5pct_start_lot": int(shift_start_5 + 1),
            "shift_10pct_start_lot": int(shift_start_10 + 1),
            "ewma_detection_lag_lots": {"plus_5pct": lag_ewma_5, "plus_10pct": lag_ewma_10},
            "p_chart_detection_lag_lots": {"plus_5pct": lag_p_5, "plus_10pct": lag_p_10},
        },
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved SPC report to {report_path}")
    return report


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    device = torch.device("cuda")
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(DATA_DIR / "metadata.csv")
    maps = np.load(DATA_DIR / "wafer_maps.npy")

    val_idx = np.flatnonzero(metadata["split"].to_numpy() == "val")
    test_idx = np.flatnonzero(metadata["split"].to_numpy() == "test")

    val_maps_u8 = np.ascontiguousarray(maps[val_idx])
    val_labels = np.ascontiguousarray(metadata["label_id"].to_numpy(dtype=np.int64)[val_idx])
    test_maps_u8 = np.ascontiguousarray(maps[test_idx])
    test_labels = np.ascontiguousarray(metadata["label_id"].to_numpy(dtype=np.int64)[test_idx])
    meta_test = metadata.iloc[test_idx].reset_index(drop=True)
    del maps, metadata

    val_maps_gpu = torch.from_numpy(val_maps_u8).to(device)
    test_maps_gpu = torch.from_numpy(test_maps_u8).to(device)
    print(f"Loaded splits: val={len(val_labels)}, test={len(test_labels)}")

    # Load TRT engines with a single shared logger
    logger = trt.Logger(trt.Logger.WARNING)
    cls_runner = SharedTRTRunner(ENGINE_CLS_FP16, logger, device)
    cam_runner = SharedTRTRunner(ENGINE_CAM_FP16, logger, device)

    # 1. One-shot test evaluation
    raw_test_logits, classes = predict_pytorch_logits(CKPT_RAW, test_maps_gpu, device)
    cal_test_logits, _ = predict_pytorch_logits(CKPT_CAL, test_maps_gpu, device)
    trt_cls_test_logits, _ = run_trt_predict(cls_runner, test_maps_gpu, batch_size=256)
    trt_cam_test_logits, trt_cam_test_cams = run_trt_predict(
        cam_runner, test_maps_gpu, batch_size=256, collect_cam=True
    )
    assert trt_cam_test_cams is not None

    num_classes = len(classes)
    label_ids = list(range(num_classes))

    eval_entries = [
        compute_eval_summary("baseline_best_fp32_raw", test_labels, raw_test_logits, num_classes),
        compute_eval_summary("baseline_calibrated_fp32", test_labels, cal_test_logits, num_classes),
        compute_eval_summary(
            "wafer_edge_fp16_trt", test_labels, trt_cls_test_logits, num_classes, ref_logits=cal_test_logits
        ),
        compute_eval_summary(
            "wafer_edge_cam_fp16_trt", test_labels, trt_cam_test_logits, num_classes, ref_logits=cal_test_logits
        ),
    ]

    print("\n=== One-Shot Test Evaluation Summary ===")
    header = (
        f"{'Model':<26} {'Acc':>7} {'Mac-P':>7} {'Mac-R':>7} {'Mac-F1':>7} "
        f"{'Wgt-F1':>7} {'noneFP':>7} {'NLL':>7} {'Brier':>7} {'ECE':>7}"
    )
    print(header)
    print("-" * len(header))
    for e in eval_entries:
        c = e["calibration"]
        print(
            f"{e['name']:<26} {e['accuracy']:>7.4f} {e['macro_precision']:>7.4f} "
            f"{e['macro_recall']:>7.4f} {e['macro_f1']:>7.4f} {e['weighted_f1']:>7.4f} "
            f"{e['none_fp_count']:>7d} {c['nll']:>7.4f} {c['brier_score']:>7.4f} {c['ece_15bins']:>7.4f}"
        )

    for e in eval_entries[2:]:
        print(
            f"  Parity {e['name']}: top-1 agree={e['top1_agreement_vs_cal_fp32']:.5f} "
            f"| max abs logit diff={e['max_abs_logit_diff_vs_cal_fp32']:.2e}"
        )

    trt_cls_preds = trt_cls_test_logits.argmax(axis=1)
    print("\n=== Full 9-Class Test Classification Report (wafer_edge_fp16.engine) ===")
    report_text = classification_report(
        test_labels,
        trt_cls_preds,
        labels=label_ids,
        target_names=classes,
        digits=4,
        zero_division=0,
    )
    print(report_text)
    report_dict = classification_report(
        test_labels,
        trt_cls_preds,
        labels=label_ids,
        target_names=classes,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    save_confusion_matrix(test_labels, trt_cls_preds, classes, TEST_CM_PATH)

    # 2. Read-only diagnostic on val Center CAM ring pattern
    center_diag = diagnose_center_cam(
        cam_runner=cam_runner,
        val_maps_gpu=val_maps_gpu,
        val_maps_u8=val_maps_u8,
        val_labels=val_labels,
        center_id=classes.index("Center"),
    )

    # 3. Test failure-mode gallery (top-9 highest-confidence misclassifications)
    error_summary = save_error_gallery(
        test_maps_u8=test_maps_u8,
        test_labels=test_labels,
        logits=trt_cam_test_logits,
        cams=trt_cam_test_cams,
        classes=classes,
        out_path=TEST_ERRORS_PATH,
    )

    results_payload = {
        "test_samples": int(len(test_labels)),
        "models": eval_entries,
        "wafer_edge_fp16_classification_report": report_dict,
        "val_center_cam_diagnostic": center_diag,
        "top9_test_errors": error_summary,
    }
    with open(TEST_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    print(f"Saved test evaluation results to {TEST_RESULTS_PATH}")

    # 4. SPC lot-level defect-rate drift monitor (control limits derived from val posteriors)
    val_trt_logits, _ = run_trt_predict(cls_runner, val_maps_gpu, batch_size=256)
    val_probs = softmax_np(val_trt_logits)
    test_probs = softmax_np(trt_cls_test_logits)

    spc_report = build_spc_monitor(
        meta_test=meta_test,
        val_probs=val_probs,
        test_probs=test_probs,
        classes=classes,
        chart_path=SPC_CHART_PATH,
        report_path=SPC_REPORT_PATH,
    )
    print(
        f"\nSPC summary ({spc_report['lot_grouping_mode']}, {spc_report['num_test_lots']} lots): "
        f"val p_bar={spc_report['val_baseline']['p_bar_defect_rate'] * 100:.2f}% | "
        f"test mean={spc_report['test_observed_mean_rates']['defect_rate'] * 100:.2f}% | "
        f"EWMA lag (+5%/+10%)={spc_report['excursion_simulation']['ewma_detection_lag_lots']}"
    )


if __name__ == "__main__":
    main()
