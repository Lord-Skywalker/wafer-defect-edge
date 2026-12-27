import argparse
import json
import sys
import time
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_and_bench_trt import TRT_TO_TORCH_DTYPE, summarize_latencies

DATA_DIR = Path("data/processed")
TRT_DIR = Path("outputs/trt")
METRICS_DIR = Path("outputs/metrics")

TRT_BENCH_PATH = METRICS_DIR / "trt_benchmark.json"
E2E_BENCH_PATH = METRICS_DIR / "e2e_benchmark.json"
BENCH_CHART_PATH = METRICS_DIR / "trt_benchmark.png"
CAM_GALLERY_PATH = METRICS_DIR / "val_cam_gallery_v2.png"

ENGINE_CLS_FP16 = TRT_DIR / "wafer_edge_fp16.engine"
ENGINE_CAM_FP16 = TRT_DIR / "wafer_edge_cam_fp16.engine"


class SharedTRTRunner:
    """TensorRT 11.5 execute_async_v3 runner sharing a single trt.Logger instance."""

    def __init__(
        self,
        engine_path: Path,
        logger: trt.Logger,
        device: torch.device,
    ) -> None:
        self.engine_path = engine_path
        self.logger = logger
        self.device = device
        self.runtime = trt.Runtime(self.logger)

        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream(device=device)

        self.input_names: list[str] = []
        self.output_names: list[str] = []
        self.tensor_dtypes: dict[str, torch.dtype] = {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            trt_dtype = self.engine.get_tensor_dtype(name)
            mode = self.engine.get_tensor_mode(name)
            self.tensor_dtypes[name] = TRT_TO_TORCH_DTYPE[trt_dtype]
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        self.input_name = self.input_names[0]
        self.input_dtype = self.tensor_dtypes[self.input_name]

    def allocate_outputs(self, batch_size: int) -> dict[str, torch.Tensor]:
        self.context.set_input_shape(self.input_name, (batch_size, 3, 64, 64))
        outputs: dict[str, torch.Tensor] = {}
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            outputs[name] = torch.empty(shape, dtype=self.tensor_dtypes[name], device=self.device)
        return outputs

    def run_preallocated(
        self,
        inp: torch.Tensor,
        outputs: dict[str, torch.Tensor],
    ) -> None:
        self.context.set_input_shape(self.input_name, tuple(inp.shape))
        self.context.set_tensor_address(self.input_name, inp.data_ptr())
        for name, out_t in outputs.items():
            self.context.set_tensor_address(name, out_t.data_ptr())
        ok = self.context.execute_async_v3(self.stream.cuda_stream)
        if not ok:
            raise RuntimeError(f"execute_async_v3 failed for {self.engine_path.name}")


def bench_e2e(
    runner: SharedTRTRunner,
    batch_size: int,
    warmup: int,
    iters: int,
    copy_cam_d2h: bool = False,
) -> dict:
    """Time pinned host uint8 -> H2D -> GPU 3ch fp16 -> TRT execute_async_v3 -> D2H -> sync."""
    device = runner.device
    h_u8 = torch.randint(0, 3, (batch_size, 64, 64), dtype=torch.uint8).pin_memory()
    d_u8 = torch.empty((batch_size, 64, 64), dtype=torch.uint8, device=device)
    d_inp = torch.empty((batch_size, 3, 64, 64), dtype=runner.input_dtype, device=device)

    outputs = runner.allocate_outputs(batch_size)
    h_logits = torch.empty(outputs["logits"].shape, dtype=outputs["logits"].dtype, pin_memory=True)
    h_cam = None
    if copy_cam_d2h:
        h_cam = torch.empty(outputs["cam"].shape, dtype=outputs["cam"].dtype, pin_memory=True)

    def step() -> None:
        with torch.cuda.stream(runner.stream):
            d_u8.copy_(h_u8, non_blocking=True)
            d_inp[:, 0] = d_u8 == 0
            d_inp[:, 1] = d_u8 == 1
            d_inp[:, 2] = d_u8 == 2
            runner.run_preallocated(d_inp, outputs)
            h_logits.copy_(outputs["logits"], non_blocking=True)
            if copy_cam_d2h and h_cam is not None:
                h_cam.copy_(outputs["cam"], non_blocking=True)
        runner.stream.synchronize()

    for _ in range(warmup):
        step()

    latencies_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        step()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return summarize_latencies(latencies_ms, batch_size)


def print_e2e_comparison(trt_bench: dict, e2e_results: dict) -> None:
    print("\n=== Steady-State vs. Full End-to-End (H2D uint8 -> 3ch FP16 -> TRT -> D2H -> sync) ===")
    header = (
        f"{'Variant':<32} {'Batch':>5} {'Pure p50':>9} {'E2E p50':>9} "
        f"{'E2E p95':>9} {'E2E p99':>9} {'Pure w/s':>10} {'E2E w/s':>10}"
    )
    print(header)
    print("-" * len(header))

    pairs = [
        ("wafer_edge_fp16", trt_bench["benchmarks"]["wafer_edge"]["wafer_edge_fp16"]),
        ("wafer_edge_cam_fp16", trt_bench["benchmarks"]["wafer_edge_cam"]["wafer_edge_cam_fp16"]),
        (
            "wafer_edge_cam_fp16_with_cam_d2h",
            trt_bench["benchmarks"]["wafer_edge_cam"]["wafer_edge_cam_fp16"],
        ),
    ]
    for name, pure_by_b in pairs:
        for b in ("1", "32", "256"):
            pure = pure_by_b[b]
            e2e = e2e_results[name][b]
            print(
                f"{name:<32} {b:>5} {pure['p50_ms']:>9.3f} {e2e['p50_ms']:>9.3f} "
                f"{e2e['p95_ms']:>9.3f} {e2e['p99_ms']:>9.3f} "
                f"{pure['wafers_per_sec']:>10,.0f} {e2e['wafers_per_sec']:>10,.0f}"
            )


def save_benchmark_chart(trt_bench: dict, e2e_results: dict, out_path: Path) -> None:
    cls_b = trt_bench["benchmarks"]["wafer_edge"]
    cam_b = trt_bench["benchmarks"]["wafer_edge_cam"]

    entries = [
        ("ORT CPU\nFP32", cls_b["ort_cpu_fp32"], "#6c7a89"),
        ("PyTorch\nFP32", cls_b["pytorch_fp32_cuda"], "#88a0b5"),
        ("TRT\nFP32", cls_b["wafer_edge_fp32"], "#4ea8de"),
        ("TRT\nTF32", cls_b["wafer_edge_tf32"], "#2ec4b6"),
        ("TRT\nFP16", cls_b["wafer_edge_fp16"], "#ff9f1c"),
        ("TRT CAM\nFP16", cam_b["wafer_edge_cam_fp16"], "#ff6b35"),
        ("TRT CAM\nFP16 (e2e)", e2e_results["wafer_edge_cam_fp16"], "#e63946"),
    ]

    labels = [e[0] for e in entries]
    lat_b1 = [e[1]["1"]["p50_ms"] for e in entries]
    tput_b256 = [e[1]["256"]["wafers_per_sec"] for e in entries]
    colors = [e[2] for e in entries]

    bg_fig = "#16191f"
    bg_ax = "#1f242d"
    fg = "#eceff4"
    grid_c = "#2e3542"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), facecolor=bg_fig)
    for ax in (ax1, ax2):
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=fg, labelsize=9)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#434c5e")
        ax.grid(axis="y", color=grid_c, linestyle="--", linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)

    x = np.arange(len(labels))
    bars1 = ax1.bar(x, lat_b1, color=colors, width=0.68, edgecolor="#111418", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("p50 latency (ms/batch)", color=fg, fontsize=10)
    ax1.set_title("Batch = 1  |  p50 Latency (lower is better)", color=fg, fontsize=11.5, pad=10)
    ax1.set_ylim(0, max(lat_b1) * 1.18)
    for bar, val in zip(bars1, lat_b1):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(lat_b1) * 0.02,
            f"{val:.2f} ms",
            ha="center",
            va="bottom",
            color=fg,
            fontsize=8.2,
            fontweight="bold",
        )

    bars2 = ax2.bar(x, tput_b256, color=colors, width=0.68, edgecolor="#111418", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Throughput (wafers/sec)", color=fg, fontsize=10)
    ax2.set_title("Batch = 256  |  Throughput (higher is better)", color=fg, fontsize=11.5, pad=10)
    ax2.set_ylim(0, max(tput_b256) * 1.18)
    for bar, val in zip(bars2, tput_b256):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(tput_b256) * 0.02,
            f"{val:,.0f}",
            ha="center",
            va="bottom",
            color=fg,
            fontsize=8.2,
            fontweight="bold",
        )

    gpu_name = trt_bench.get("gpu_name", "GPU")
    trt_ver = trt_bench.get("versions", {}).get("tensorrt", "?")
    fig.suptitle(
        f"WaferEdgeCNN Benchmark  |  {gpu_name}  |  TensorRT {trt_ver}",
        color=fg,
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Non-e2e bars: steady-state pure inference (pre-allocated GPU buffers). "
        "e2e bar: pinned host uint8 -> H2D -> GPU 3ch FP16 -> TRT -> D2H -> sync.",
        ha="center",
        color="#a3adb9",
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=bg_fig)
    plt.close(fig)
    print(f"Saved benchmark chart to {out_path}")


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / ex.sum(axis=1, keepdims=True)


def run_cam_on_val(
    runner: SharedTRTRunner,
    val_maps_gpu: torch.Tensor,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    n = val_maps_gpu.shape[0]
    logits_list: list[np.ndarray] = []
    cam_list: list[np.ndarray] = []
    buf_cache: dict[int, dict[str, torch.Tensor]] = {}

    with torch.cuda.stream(runner.stream):
        for start in range(0, n, batch_size):
            x_u8 = val_maps_gpu[start : start + batch_size]
            bs = x_u8.shape[0]
            x = torch.stack((x_u8 == 0, x_u8 == 1, x_u8 == 2), dim=1).to(runner.input_dtype).contiguous()
            if bs not in buf_cache:
                buf_cache[bs] = runner.allocate_outputs(bs)
            outputs = buf_cache[bs]

            runner.run_preallocated(x, outputs)
            runner.stream.synchronize()

            logits_list.append(outputs["logits"].float().cpu().numpy())
            cam_list.append(outputs["cam"].float().cpu().numpy())

    return np.concatenate(logits_list, axis=0), np.concatenate(cam_list, axis=0)


def save_cam_gallery_v2(
    runner: SharedTRTRunner,
    val_maps_gpu: torch.Tensor,
    val_maps_u8: np.ndarray,
    val_labels: np.ndarray,
    classes: list[str],
    out_path: Path,
) -> None:
    print("\nRunning wafer_edge_cam_fp16.engine on all val wafers for CAM gallery v2...")
    logits, cams = run_cam_on_val(runner, val_maps_gpu, batch_size=256)
    probs = softmax_np(logits)
    preds = logits.argmax(axis=1)

    dark_slate = "#1c222b"
    wafer_cmap = ListedColormap([dark_slate, "#b8c2cc", "#ff8c2a"])
    inferno = plt.get_cmap("inferno")

    bg_fig = "#12161c"
    fg = "#eceff4"
    fig = plt.figure(figsize=(14.5, 11.2), facecolor=bg_fig)
    outer = gridspec.GridSpec(3, 3, wspace=0.14, hspace=0.26, left=0.02, right=0.98, top=0.91, bottom=0.03)

    print("\nSelected val samples for CAM gallery v2:")
    for cls_id, cls_name in enumerate(classes):
        correct_idx = np.flatnonzero((val_labels == cls_id) & (preds == cls_id))
        if len(correct_idx) == 0:
            raise RuntimeError(f"No correctly classified val sample found for class '{cls_name}'")

        cls_probs = probs[correct_idx, cls_id]
        mid_mask = (cls_probs >= 0.85) & (cls_probs <= 0.995)
        pool = correct_idx[mid_mask] if mid_mask.any() else correct_idx

        if cls_name == "Center":
            # Prefer defect centroid closest to wafer center (32, 32)
            best_idx = int(pool[0])
            best_dist = float("inf")
            for idx in pool:
                ys, xs = np.nonzero(val_maps_u8[idx] == 2)
                if len(ys) == 0:
                    continue
                cy, cx = float(ys.mean()), float(xs.mean())
                dist = float(np.hypot(cy - 32.0, cx - 32.0))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = int(idx)
            chosen_idx = best_idx
        else:
            pool_probs = probs[pool, cls_id]
            chosen_idx = int(pool[np.argmax(pool_probs)])

        wafer_u8 = val_maps_u8[chosen_idx]
        wafer_mask = wafer_u8 > 0
        prob = float(probs[chosen_idx, cls_id])
        cam_8x8 = cams[chosen_idx, cls_id]

        cam_t = torch.from_numpy(cam_8x8).unsqueeze(0).unsqueeze(0)
        cam_64 = F.interpolate(
            cam_t, size=(64, 64), mode="bilinear", align_corners=False
        )[0, 0].numpy()

        # Positive CAM energy inside wafer_map > 0
        pos_cam = np.maximum(cam_64, 0.0)
        total_energy = float(pos_cam.sum())
        inside_pct = (float(pos_cam[wafer_mask].sum()) / max(total_energy, 1e-8)) * 100.0
        print(f"  {cls_name:<10s} | val#{chosen_idx:<5d} | p={prob * 100:5.2f}% | CAM energy inside wafer: {inside_pct:5.1f}%")

        # Min-max normalize strictly over wafer_map > 0 pixels
        masked_vals = cam_64[wafer_mask]
        c_min, c_max = float(masked_vals.min()), float(masked_vals.max())
        cam_norm = np.zeros_like(cam_64, dtype=np.float32)
        cam_norm[wafer_mask] = (masked_vals - c_min) / max(c_max - c_min, 1e-8)

        # Build solid dark slate RGBA image with inferno heatmap only inside wafer
        heat_rgba = inferno(cam_norm)
        bg_rgba = np.array([28 / 255.0, 34 / 255.0, 43 / 255.0, 1.0], dtype=np.float32)
        heat_rgba[~wafer_mask] = bg_rgba

        inner = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[cls_id], wspace=0.04)
        ax_left = fig.add_subplot(inner[0])
        ax_right = fig.add_subplot(inner[1])

        for ax in (ax_left, ax_right):
            ax.set_facecolor(dark_slate)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#2e3542")
                sp.set_linewidth(0.8)

        # Left: raw 3-class wafer map
        ax_left.imshow(wafer_u8, cmap=wafer_cmap, vmin=0, vmax=2, interpolation="nearest")

        # Right: wafer-masked Forward-Pass CAM + faint wafer boundary & defect outline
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

        # Cell title centered over the pair
        left_pos = ax_left.get_position()
        right_pos = ax_right.get_position()
        cx = 0.5 * (left_pos.x0 + right_pos.x1)
        fig.text(
            cx,
            left_pos.y1 + 0.008,
            f"{cls_name}  |  p={prob * 100:.1f}%  |  val#{chosen_idx}",
            ha="center",
            va="bottom",
            color=fg,
            fontsize=10.5,
            fontweight="bold",
        )

    fig.suptitle(
        "Wafer-Masked Forward-Pass CAM Gallery  |  TensorRT FP16 (wafer_edge_cam_fp16.engine)",
        color=fg,
        fontsize=14,
        fontweight="bold",
        y=0.965,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)
    print(f"Saved CAM gallery v2 to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end TRT benchmark, summary chart, and wafer-masked CAM gallery v2."
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    device = torch.device("cuda")
    with open(DATA_DIR / "label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)
    classes = [name for name, _ in sorted(label_map.items(), key=lambda kv: kv[1])]

    with open(TRT_BENCH_PATH, "r", encoding="utf-8") as f:
        trt_bench = json.load(f)

    # Single shared TensorRT logger
    logger = trt.Logger(trt.Logger.WARNING)
    cls_runner = SharedTRTRunner(ENGINE_CLS_FP16, logger, device)
    cam_runner = SharedTRTRunner(ENGINE_CAM_FP16, logger, device)

    # 1. Realistic end-to-end latency benchmark
    batch_sizes = [1, 32, 256]
    e2e_results: dict[str, dict[str, dict]] = {
        "wafer_edge_fp16": {},
        "wafer_edge_cam_fp16": {},
        "wafer_edge_cam_fp16_with_cam_d2h": {},
    }

    for b in batch_sizes:
        bk = str(b)
        e2e_results["wafer_edge_fp16"][bk] = bench_e2e(
            cls_runner, b, args.warmup, args.iters, copy_cam_d2h=False
        )
        e2e_results["wafer_edge_cam_fp16"][bk] = bench_e2e(
            cam_runner, b, args.warmup, args.iters, copy_cam_d2h=False
        )
        e2e_results["wafer_edge_cam_fp16_with_cam_d2h"][bk] = bench_e2e(
            cam_runner, b, args.warmup, args.iters, copy_cam_d2h=True
        )

    print_e2e_comparison(trt_bench, e2e_results)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    e2e_payload = {
        "gpu_name": torch.cuda.get_device_name(0),
        "tensorrt_version": trt.__version__,
        "args": vars(args),
        "timing_method": (
            "time.perf_counter() around pinned host uint8 (B, 64, 64) -> async H2D -> "
            "GPU 3-channel binary expansion cast to float16 -> TensorRT execute_async_v3 -> "
            "async D2H -> stream.synchronize()."
        ),
        "results": e2e_results,
    }
    with open(E2E_BENCH_PATH, "w", encoding="utf-8") as f:
        json.dump(e2e_payload, f, indent=2)
    print(f"\nSaved end-to-end benchmark metrics to {E2E_BENCH_PATH}")

    # 2. Benchmark summary chart
    save_benchmark_chart(trt_bench, e2e_results, BENCH_CHART_PATH)

    # 3. Wafer-masked, side-by-side Forward-Pass CAM gallery (val split ONLY, test untouched)
    metadata = pd.read_csv(DATA_DIR / "metadata.csv")
    val_idx = np.flatnonzero(metadata["split"].to_numpy() == "val")
    maps = np.load(DATA_DIR / "wafer_maps.npy")
    val_maps_u8 = np.ascontiguousarray(maps[val_idx])
    val_labels = np.ascontiguousarray(metadata["label_id"].to_numpy(dtype=np.int64)[val_idx])
    del maps, metadata

    val_maps_gpu = torch.from_numpy(val_maps_u8).to(device)
    save_cam_gallery_v2(
        runner=cam_runner,
        val_maps_gpu=val_maps_gpu,
        val_maps_u8=val_maps_u8,
        val_labels=val_labels,
        classes=classes,
        out_path=CAM_GALLERY_PATH,
    )


if __name__ == "__main__":
    main()
