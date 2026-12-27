import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import tensorrt as trt
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.nn.utils.fusion import fuse_conv_bn_eval

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from calibrate_and_export import WaferEdgeCAM
from train_baseline import WaferEdgeCNN, to_3ch_binary

DATA_DIR = Path("data/processed")
CAL_CHECKPOINT_PATH = Path("outputs/checkpoints/baseline_calibrated.pt")
ONNX_DIR = Path("outputs/onnx")
TRT_DIR = Path("outputs/trt")
METRICS_DIR = Path("outputs/metrics")
BENCH_JSON_PATH = METRICS_DIR / "trt_benchmark.json"

ONNX_FP32 = ONNX_DIR / "wafer_edge.onnx"
ONNX_CAM_FP32 = ONNX_DIR / "wafer_edge_cam.onnx"
ONNX_FP16 = ONNX_DIR / "wafer_edge_fp16.onnx"
ONNX_CAM_FP16 = ONNX_DIR / "wafer_edge_cam_fp16.onnx"

ENGINE_SPECS = [
    ("wafer_edge_fp32", ONNX_FP32, TRT_DIR / "wafer_edge_fp32.engine", "clear"),
    ("wafer_edge_tf32", ONNX_FP32, TRT_DIR / "wafer_edge_tf32.engine", "set"),
    ("wafer_edge_fp16", ONNX_FP16, TRT_DIR / "wafer_edge_fp16.engine", None),
    ("wafer_edge_cam_fp32", ONNX_CAM_FP32, TRT_DIR / "wafer_edge_cam_fp32.engine", "clear"),
    ("wafer_edge_cam_fp16", ONNX_CAM_FP16, TRT_DIR / "wafer_edge_cam_fp16.engine", None),
]

TRT_TO_TORCH_DTYPE = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.INT32: torch.int32,
    trt.DataType.INT64: torch.int64,
    trt.DataType.BOOL: torch.bool,
    trt.DataType.UINT8: torch.uint8,
}
if hasattr(trt.DataType, "BF16"):
    TRT_TO_TORCH_DTYPE[trt.DataType.BF16] = torch.bfloat16


def fuse_wafer_edge_model(model: nn.Module) -> nn.Module:
    """Fuse Conv2d + BatchNorm2d pairs in-place on a deep copy in FP32 eval mode."""
    fused = copy.deepcopy(model).eval()

    # Fuse stem: Sequential(Conv2d, BatchNorm2d, ReLU)
    if (
        isinstance(fused.stem, nn.Sequential)
        and len(fused.stem) >= 2
        and isinstance(fused.stem[0], nn.Conv2d)
        and isinstance(fused.stem[1], nn.BatchNorm2d)
    ):
        fused.stem[0] = fuse_conv_bn_eval(fused.stem[0], fused.stem[1])
        fused.stem[1] = nn.Identity()

    # Fuse every ResBlock inside stages
    for stage in fused.stages:
        for block in stage:
            if isinstance(block.conv1, nn.Conv2d) and isinstance(block.bn1, nn.BatchNorm2d):
                block.conv1 = fuse_conv_bn_eval(block.conv1, block.bn1)
                block.bn1 = nn.Identity()
            if isinstance(block.conv2, nn.Conv2d) and isinstance(block.bn2, nn.BatchNorm2d):
                block.conv2 = fuse_conv_bn_eval(block.conv2, block.bn2)
                block.bn2 = nn.Identity()
            if (
                isinstance(block.shortcut, nn.Sequential)
                and len(block.shortcut) == 2
                and isinstance(block.shortcut[0], nn.Conv2d)
                and isinstance(block.shortcut[1], nn.BatchNorm2d)
            ):
                block.shortcut[0] = fuse_conv_bn_eval(block.shortcut[0], block.shortcut[1])
                block.shortcut[1] = nn.Identity()

    return fused.eval()


def export_self_contained_fp16_onnx(
    model_fp16: nn.Module,
    dummy_input_fp16: torch.Tensor,
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict,
) -> int:
    """Export native FP16 ONNX with inline weights and verify single-file integrity."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path = Path(str(out_path) + ".data")
    last_exc: Exception | None = None

    for opset in (18, 17):
        try:
            try:
                torch.onnx.export(
                    model_fp16,
                    dummy_input_fp16,
                    str(out_path),
                    export_params=True,
                    opset_version=opset,
                    do_constant_folding=True,
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=dynamic_axes,
                    save_as_external_data=False,
                )
            except TypeError:
                torch.onnx.export(
                    model_fp16,
                    dummy_input_fp16,
                    str(out_path),
                    export_params=True,
                    opset_version=opset,
                    do_constant_folding=True,
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=dynamic_axes,
                )

            # Guarantee inline single-file weights
            loaded = onnx.load(str(out_path), load_external_data=True)
            onnx.save_model(loaded, str(out_path), save_as_external_data=False)

            size_bytes = out_path.stat().st_size
            assert size_bytes > 1_000_000, (
                f"Expected self-contained ONNX > 1 MB, got {size_bytes} bytes for {out_path}"
            )
            checked = onnx.load(str(out_path), load_external_data=False)
            onnx.checker.check_model(checked)

            if sidecar_path.exists():
                sidecar_path.unlink()
            return opset
        except Exception as exc:
            print(f"FP16 ONNX export failed for {out_path.name} with opset {opset}: {exc}")
            last_exc = exc

    assert last_exc is not None
    raise last_exc


def build_trt_engine(
    onnx_path: Path,
    engine_path: Path,
    tf32_mode: str | None,
    rebuild: bool,
) -> float:
    """Build (or reuse) a TensorRT 11.5 engine with one optimization profile."""
    if engine_path.exists() and not rebuild:
        size_mb = engine_path.stat().st_size / (1024 ** 2)
        print(f"Skipping existing engine: {engine_path} ({size_mb:.2f} MB)")
        return size_mb

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    try:
        network = builder.create_network()
    except TypeError:
        network = builder.create_network(0)

    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"Failed to parse {onnx_path}:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

    if tf32_mode == "clear":
        config.clear_flag(trt.BuilderFlag.TF32)
    elif tf32_mode == "set":
        config.set_flag(trt.BuilderFlag.TF32)

    input_name = network.get_input(0).name
    profile = builder.create_optimization_profile()
    profile.set_shape(input_name, (1, 3, 64, 64), (32, 3, 64, 64), (256, 3, 64, 64))
    config.add_optimization_profile(profile)

    print(f"Building {engine_path.name} from {onnx_path.name} (tf32={tf32_mode or 'default'})...")
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT build_serialized_network returned None for {engine_path}")

    with open(engine_path, "wb") as f:
        f.write(bytes(serialized))

    size_mb = engine_path.stat().st_size / (1024 ** 2)
    elapsed = time.perf_counter() - t0
    print(f"  Built {engine_path.name} ({size_mb:.2f} MB) in {elapsed:.1f}s")
    return size_mb


class TRTRunner:
    """Thin TensorRT 11.5 execute_async_v3 runner reading tensor metadata dynamically."""

    def __init__(self, engine_path: Path, device: torch.device) -> None:
        self.engine_path = engine_path
        self.device = device
        self.logger = trt.Logger(trt.Logger.WARNING)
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

    def predict_all(
        self,
        val_maps_gpu: torch.Tensor,
        batch_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        n = val_maps_gpu.shape[0]
        logits_chunks: list[np.ndarray] = []
        first_cam: np.ndarray | None = None
        buf_cache: dict[int, dict[str, torch.Tensor]] = {}

        with torch.cuda.stream(self.stream):
            for start in range(0, n, batch_size):
                x_u8 = val_maps_gpu[start : start + batch_size]
                bs = x_u8.shape[0]
                x = to_3ch_binary(x_u8).to(dtype=self.input_dtype).contiguous()
                if bs not in buf_cache:
                    buf_cache[bs] = self.allocate_outputs(bs)
                outputs = buf_cache[bs]

                self.run_preallocated(x, outputs)
                self.stream.synchronize()

                logits_np = outputs["logits"].float().cpu().numpy()
                assert np.isfinite(logits_np).all(), f"NaN/Inf in logits for {self.engine_path.name}"
                logits_chunks.append(logits_np)

                if start == 0 and "cam" in outputs:
                    cam_np = outputs["cam"].float().cpu().numpy()
                    assert np.isfinite(cam_np).all(), f"NaN/Inf in CAM for {self.engine_path.name}"
                    first_cam = cam_np.copy()

        return np.concatenate(logits_chunks, axis=0), first_cam


@torch.no_grad()
def predict_pytorch_all(
    model: nn.Module,
    val_maps_gpu: torch.Tensor,
    dtype: torch.dtype,
    batch_size: int = 256,
    is_cam: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    model.eval()
    n = val_maps_gpu.shape[0]
    logits_chunks: list[np.ndarray] = []
    first_cam: np.ndarray | None = None

    for start in range(0, n, batch_size):
        x = to_3ch_binary(val_maps_gpu[start : start + batch_size]).to(dtype=dtype)
        out = model(x)
        if is_cam:
            logits, cam = out
            if start == 0:
                cam_np = cam.float().cpu().numpy()
                assert np.isfinite(cam_np).all(), "NaN/Inf in PyTorch CAM"
                first_cam = cam_np
        else:
            logits = out

        logits_np = logits.float().cpu().numpy()
        assert np.isfinite(logits_np).all(), "NaN/Inf in PyTorch logits"
        logits_chunks.append(logits_np)

    return np.concatenate(logits_chunks, axis=0), first_cam


def summarize_latencies(latencies_ms: list[float], batch_size: int) -> dict:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "wafers_per_sec": float(batch_size / (mean_ms / 1000.0)),
    }


@torch.no_grad()
def bench_pytorch_cuda(
    model: nn.Module,
    batch_size: int,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict:
    model.eval()
    x = torch.rand((batch_size, 3, 64, 64), dtype=dtype, device=device)
    stream = torch.cuda.current_stream(device)

    for _ in range(warmup):
        model(x)
    torch.cuda.synchronize(device)

    latencies: list[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    for _ in range(iters):
        start_ev.record(stream)
        model(x)
        end_ev.record(stream)
        end_ev.synchronize()
        latencies.append(float(start_ev.elapsed_time(end_ev)))

    return summarize_latencies(latencies, batch_size)


def bench_trt_cuda(
    runner: TRTRunner,
    batch_size: int,
    warmup: int,
    iters: int,
) -> dict:
    x = torch.rand((batch_size, 3, 64, 64), dtype=runner.input_dtype, device=runner.device)
    outputs = runner.allocate_outputs(batch_size)

    for _ in range(warmup):
        runner.run_preallocated(x, outputs)
    runner.stream.synchronize()

    latencies: list[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    for _ in range(iters):
        start_ev.record(runner.stream)
        runner.run_preallocated(x, outputs)
        end_ev.record(runner.stream)
        end_ev.synchronize()
        latencies.append(float(start_ev.elapsed_time(end_ev)))

    return summarize_latencies(latencies, batch_size)


def bench_ort_cpu(
    onnx_path: Path,
    batch_size: int,
) -> dict:
    if batch_size == 256:
        warmup, iters = 2, 10
    else:
        warmup, iters = 10, 30

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = np.random.rand(batch_size, 3, 64, 64).astype(np.float32)

    for _ in range(warmup):
        session.run(["logits"], {"input": x})

    latencies: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        session.run(["logits"], {"input": x})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    res = summarize_latencies(latencies, batch_size)
    res["warmup"] = warmup
    res["iters"] = iters
    return res


def compute_parity_row(
    name: str,
    y_true: np.ndarray,
    logits: np.ndarray,
    ref_logits: np.ndarray,
    num_classes: int,
    engine_mb: float | None = None,
    max_cam_diff: float | None = None,
) -> dict:
    preds = logits.argmax(axis=1)
    ref_preds = ref_logits.argmax(axis=1)
    acc = float((preds == y_true).mean())
    macro_f1 = float(
        f1_score(y_true, preds, labels=list(range(num_classes)), average="macro", zero_division=0)
    )
    agree = float((preds == ref_preds).mean())
    max_logit_diff = float(np.abs(logits - ref_logits).max())

    return {
        "name": name,
        "val_acc": acc,
        "val_macro_f1": macro_f1,
        "top1_agreement": agree,
        "max_abs_logit_diff": max_logit_diff,
        "max_abs_cam_diff": max_cam_diff,
        "engine_mb": engine_mb,
    }


def print_parity_table(rows: list[dict]) -> None:
    print("\n=== Full Val Parity & Accuracy (17,293 wafers, test untouched) ===")
    header = (
        f"{'Runtime':<22} {'Acc':>8} {'Macro-F1':>9} {'Top1-Agr':>9} "
        f"{'MaxLogitΔ':>11} {'MaxCAMΔ':>10} {'Size(MB)':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        cam_str = f"{r['max_abs_cam_diff']:.2e}" if r["max_abs_cam_diff"] is not None else "-"
        size_str = f"{r['engine_mb']:.2f}" if r["engine_mb"] is not None else "-"
        print(
            f"{r['name']:<22} {r['val_acc']:>8.4f} {r['val_macro_f1']:>9.4f} "
            f"{r['top1_agreement']:>9.5f} {r['max_abs_logit_diff']:>11.2e} "
            f"{cam_str:>10} {size_str:>9}"
        )


def print_bench_table(title: str, results: dict[str, dict[str, dict]]) -> None:
    print(f"\n=== {title} (steady-state pure inference, pre-allocated buffers) ===")
    header = (
        f"{'Runtime':<22} {'Batch':>6} {'p50(ms)':>9} {'p95(ms)':>9} "
        f"{'p99(ms)':>9} {'wafers/s':>12}"
    )
    print(header)
    print("-" * len(header))
    for runtime_name, by_batch in results.items():
        for b_key, m in by_batch.items():
            print(
                f"{runtime_name:<22} {b_key:>6} {m['p50_ms']:>9.3f} {m['p95_ms']:>9.3f} "
                f"{m['p99_ms']:>9.3f} {m['wafers_per_sec']:>12,.1f}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export FP16 ONNX, build TensorRT 11.5 engines, verify parity, and benchmark."
    )
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild existing FP16 ONNX & engines.")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for TensorRT build and benchmark.")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}")
    print(f"Versions: torch={torch.__version__}, tensorrt={trt.__version__}, onnxruntime={ort.__version__}")
    print("Note: Benchmarks measure steady-state pure inference on pre-allocated buffers (no H2D or uint8->3ch).")

    # Load calibrated checkpoint & val split ONLY (never touch test)
    ckpt = torch.load(CAL_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model_config = ckpt["model_config"]
    classes = ckpt["classes"]
    num_classes = len(classes)

    metadata = pd.read_csv(DATA_DIR / "metadata.csv")
    val_idx = np.flatnonzero(metadata["split"].to_numpy() == "val")
    maps = np.load(DATA_DIR / "wafer_maps.npy")
    val_maps_gpu = torch.from_numpy(np.ascontiguousarray(maps[val_idx])).to(device)
    val_labels = np.ascontiguousarray(metadata["label_id"].to_numpy(dtype=np.int64)[val_idx])
    del maps, metadata
    print(f"Loaded val split only on GPU: {len(val_labels)} wafers")

    # Build FP32 models
    base_fp32 = WaferEdgeCNN(**model_config).eval()
    base_fp32.load_state_dict(ckpt["model_state_dict"])
    cam_fp32 = WaferEdgeCAM(base_fp32).eval()

    # Step 1: Fuse Conv+BN in FP32, verify parity < 1e-4, then export self-contained FP16 ONNX
    need_fp16_cls = args.rebuild or not ONNX_FP16.exists()
    need_fp16_cam = args.rebuild or not ONNX_CAM_FP16.exists()
    fused_cls_fp32 = fuse_wafer_edge_model(base_fp32)
    fused_cam_fp32 = fuse_wafer_edge_model(cam_fp32)

    check_x = to_3ch_binary(val_maps_gpu[:256]).cpu()
    with torch.no_grad():
        fuse_cls_diff = float((fused_cls_fp32(check_x) - base_fp32(check_x)).abs().max().item())
        fuse_cam_diff = float((fused_cam_fp32(check_x)[0] - cam_fp32(check_x)[0]).abs().max().item())
    print(f"Conv+BN fusion parity (FP32, n=256): cls={fuse_cls_diff:.2e}, cam={fuse_cam_diff:.2e}")
    assert fuse_cls_diff < 1e-4, f"Fused cls logit diff too high: {fuse_cls_diff}"
    assert fuse_cam_diff < 1e-4, f"Fused cam logit diff too high: {fuse_cam_diff}"

    opsets_fp16: dict[str, int | str] = {}
    if need_fp16_cls or need_fp16_cam:
        dummy_fp16 = torch.zeros((1, 3, 64, 64), dtype=torch.float16, device=device)
        if need_fp16_cls:
            opset = export_self_contained_fp16_onnx(
                model_fp16=fused_cls_fp32.to(device).half().eval(),
                dummy_input_fp16=dummy_fp16,
                out_path=ONNX_FP16,
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            )
            opsets_fp16["wafer_edge_fp16"] = opset
            print(f"Exported {ONNX_FP16} (opset {opset}, {ONNX_FP16.stat().st_size / (1024**2):.2f} MB)")
        if need_fp16_cam:
            opset = export_self_contained_fp16_onnx(
                model_fp16=fused_cam_fp32.to(device).half().eval(),
                dummy_input_fp16=dummy_fp16,
                out_path=ONNX_CAM_FP16,
                input_names=["input"],
                output_names=["logits", "cam"],
                dynamic_axes={
                    "input": {0: "batch"},
                    "logits": {0: "batch"},
                    "cam": {0: "batch"},
                },
            )
            opsets_fp16["wafer_edge_cam_fp16"] = opset
            print(f"Exported {ONNX_CAM_FP16} (opset {opset}, {ONNX_CAM_FP16.stat().st_size / (1024**2):.2f} MB)")
    else:
        print("Skipping existing FP16 ONNX exports (pass --rebuild to overwrite).")

    # Step 2: Build 5 TensorRT 11.5 engines
    print()
    engine_sizes_mb: dict[str, float] = {}
    for eng_name, onnx_src, eng_path, tf32_mode in ENGINE_SPECS:
        engine_sizes_mb[eng_name] = build_trt_engine(onnx_src, eng_path, tf32_mode, args.rebuild)

    # Step 3: Full val parity & accuracy check (17,293 wafers)
    pt_cls_fp32 = base_fp32.to(device).eval()
    pt_cls_fp16 = copy.deepcopy(base_fp32).to(device).half().eval()
    pt_cam_fp32 = cam_fp32.to(device).eval()
    pt_cam_fp16 = copy.deepcopy(cam_fp32).to(device).half().eval()

    ref_logits, _ = predict_pytorch_all(pt_cls_fp32, val_maps_gpu, torch.float32, batch_size=256)
    _, ref_cam_256 = predict_pytorch_all(
        pt_cam_fp32, val_maps_gpu[:256], torch.float32, batch_size=256, is_cam=True
    )
    assert ref_cam_256 is not None

    parity_rows: list[dict] = [
        compute_parity_row("pytorch_fp32", val_labels, ref_logits, ref_logits, num_classes)
    ]

    pt16_logits, _ = predict_pytorch_all(pt_cls_fp16, val_maps_gpu, torch.float16, batch_size=256)
    parity_rows.append(
        compute_parity_row("pytorch_fp16", val_labels, pt16_logits, ref_logits, num_classes)
    )

    runners: dict[str, TRTRunner] = {}
    for eng_name, _, eng_path, _ in ENGINE_SPECS:
        runner = TRTRunner(eng_path, device)
        runners[eng_name] = runner
        logits, cam_256 = runner.predict_all(val_maps_gpu, batch_size=256)
        max_cam_diff = float(np.abs(cam_256 - ref_cam_256).max()) if cam_256 is not None else None
        parity_rows.append(
            compute_parity_row(
                name=eng_name,
                y_true=val_labels,
                logits=logits,
                ref_logits=ref_logits,
                num_classes=num_classes,
                engine_mb=engine_sizes_mb[eng_name],
                max_cam_diff=max_cam_diff,
            )
        )

    print_parity_table(parity_rows)

    # Step 4: Steady-state inference benchmarks (batch = 1, 32, 256)
    batch_sizes = [1, 32, 256]
    bench_cls: dict[str, dict[str, dict]] = {}
    bench_cam: dict[str, dict[str, dict]] = {}

    for b in batch_sizes:
        bk = str(b)
        bench_cls.setdefault("pytorch_fp32_cuda", {})[bk] = bench_pytorch_cuda(
            pt_cls_fp32, b, torch.float32, args.warmup, args.iters, device
        )
        bench_cls.setdefault("pytorch_fp16_cuda", {})[bk] = bench_pytorch_cuda(
            pt_cls_fp16, b, torch.float16, args.warmup, args.iters, device
        )
        bench_cls.setdefault("ort_cpu_fp32", {})[bk] = bench_ort_cpu(ONNX_FP32, b)
        for eng_name in ("wafer_edge_fp32", "wafer_edge_tf32", "wafer_edge_fp16"):
            bench_cls.setdefault(eng_name, {})[bk] = bench_trt_cuda(
                runners[eng_name], b, args.warmup, args.iters
            )

        bench_cam.setdefault("pytorch_fp32_cuda", {})[bk] = bench_pytorch_cuda(
            pt_cam_fp32, b, torch.float32, args.warmup, args.iters, device
        )
        bench_cam.setdefault("pytorch_fp16_cuda", {})[bk] = bench_pytorch_cuda(
            pt_cam_fp16, b, torch.float16, args.warmup, args.iters, device
        )
        for eng_name in ("wafer_edge_cam_fp32", "wafer_edge_cam_fp16"):
            bench_cam.setdefault(eng_name, {})[bk] = bench_trt_cuda(
                runners[eng_name], b, args.warmup, args.iters,
            )

    print_bench_table("wafer_edge", bench_cls)
    print_bench_table("wafer_edge_cam", bench_cam)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "gpu_name": gpu_name,
        "versions": {
            "torch": torch.__version__,
            "tensorrt": trt.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "benchmark_note": (
            "Steady-state pure inference on pre-allocated input/output buffers "
            "(no H2D copy or uint8->3ch conversion inside the timed loop)."
        ),
        "args": vars(args),
        "val_samples": int(len(val_labels)),
        "conv_bn_fusion_parity_fp32": {
            "cls_max_abs_diff": fuse_cls_diff,
            "cam_max_abs_diff": fuse_cam_diff,
        },
        "fp16_onnx_opsets": opsets_fp16,
        "engine_sizes_mb": engine_sizes_mb,
        "parity": parity_rows,
        "benchmarks": {
            "wafer_edge": bench_cls,
            "wafer_edge_cam": bench_cam,
        },
    }
    with open(BENCH_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved full benchmark report to {BENCH_JSON_PATH}")


if __name__ == "__main__":
    main()
