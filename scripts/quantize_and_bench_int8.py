import argparse
import gc
import json
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import tensorrt as trt
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
from sklearn.metrics import f1_score, recall_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_and_bench_trt import bench_trt_cuda, summarize_latencies
from eval_e2e_and_visuals import SharedTRTRunner, bench_e2e, softmax_np
from final_eval_and_spc import compute_calibration_metrics, run_trt_predict

DATA_DIR = Path("data/processed")
ONNX_FP32_CAM = Path("outputs/onnx/wafer_edge_cam.onnx")
ONNX_INT8_CAM = Path("outputs/onnx/wafer_edge_cam_int8.onnx")
ENGINE_FP16_CAM = Path("outputs/trt/wafer_edge_cam_fp16.engine")
ENGINE_INT8_CAM = Path("outputs/trt/wafer_edge_cam_int8.engine")

METRICS_DIR = Path("outputs/metrics")
TRT_BENCH_JSON = METRICS_DIR / "trt_benchmark.json"
E2E_BENCH_JSON = METRICS_DIR / "e2e_benchmark.json"
TEST_RESULTS_JSON = METRICS_DIR / "test_results.json"
INT8_EVAL_JSON = METRICS_DIR / "int8_quant_eval.json"

MAX_CAL_PER_CLASS = 112
RNG_SEED = 42


def to_3ch_binary_np(maps_u8: np.ndarray) -> np.ndarray:
    """Exact NumPy equivalent of train_baseline.to_3ch_binary: (B, H, W) -> (B, 3, H, W) float32."""
    return np.stack((maps_u8 == 0, maps_u8 == 1, maps_u8 == 2), axis=1).astype(np.float32)


class WaferCalibrationDataReader(CalibrationDataReader):
    """Streaming CalibrationDataReader yielding small float32 batches from compact uint8 maps."""

    def __init__(
        self,
        cal_maps_u8: np.ndarray,
        input_name: str = "input",
        batch_size: int = 16,
    ) -> None:
        self.cal_maps_u8 = cal_maps_u8
        self.input_name = input_name
        self.batch_size = batch_size
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self.cal_maps_u8):
            return None
        end = min(self._index + self.batch_size, len(self.cal_maps_u8))
        batch_u8 = self.cal_maps_u8[self._index : end]
        self._index = end
        return {self.input_name: to_3ch_binary_np(batch_u8)}

    def rewind(self) -> None:
        self._index = 0


def build_balanced_calibration_set(
    train_maps_u8: np.ndarray,
    train_labels: np.ndarray,
    classes: list[str],
    max_per_class: int = MAX_CAL_PER_CLASS,
    seed: int = RNG_SEED,
) -> tuple[np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(seed)
    chosen_indices: list[np.ndarray] = []
    counts_by_class: dict[str, int] = {}

    for cls_id, cls_name in enumerate(classes):
        cls_idx = np.flatnonzero(train_labels == cls_id)
        take = min(max_per_class, len(cls_idx))
        if len(cls_idx) > take:
            picked = rng.choice(cls_idx, size=take, replace=False)
        else:
            picked = cls_idx.copy()
        picked.sort()
        chosen_indices.append(picked)
        counts_by_class[cls_name] = int(len(picked))

    all_idx = np.concatenate(chosen_indices)
    return np.ascontiguousarray(train_maps_u8[all_idx]), counts_by_class


def find_stem_conv_node(onnx_path: Path) -> str | None:
    """Find the first Conv node (stem) in topological order."""
    model = onnx.load(str(onnx_path))
    for node in model.graph.node:
        if node.op_type == "Conv":
            return node.name
    return None


def find_cam_output_conv_node(onnx_path: Path) -> str | None:
    """Find the Conv node directly producing the 'cam' output (or the last Conv node)."""
    model = onnx.load(str(onnx_path))
    for node in model.graph.node:
        if node.op_type == "Conv" and "cam" in node.output:
            return node.name
    conv_nodes = [node.name for node in model.graph.node if node.op_type == "Conv"]
    return conv_nodes[-1] if conv_nodes else None


def assert_no_int32_dequant(onnx_model: onnx.ModelProto) -> None:
    """Assert no DequantizeLinear node takes an INT32 initializer (TRT Q/DQ compatibility)."""
    int32_inits = {
        init.name for init in onnx_model.graph.initializer if init.data_type == onnx.TensorProto.INT32
    }
    int32_dq = [
        node.name
        for node in onnx_model.graph.node
        if node.op_type == "DequantizeLinear" and any(inp in int32_inits for inp in node.input)
    ]
    assert not int32_dq, f"Found DequantizeLinear nodes with INT32 inputs: {int32_dq}"


def run_ort_predict_all(
    onnx_path: Path,
    maps_u8: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    chunks: list[np.ndarray] = []
    for start in range(0, len(maps_u8), batch_size):
        inp = to_3ch_binary_np(maps_u8[start : start + batch_size])
        logits = session.run(["logits"], {"input": inp})[0]
        assert np.isfinite(logits).all(), f"NaN/Inf in ORT logits for {onnx_path.name}"
        chunks.append(logits.astype(np.float32, copy=False))
    return np.concatenate(chunks, axis=0)


def bench_ort_cpu_cam(onnx_path: Path, batch_size: int) -> dict:
    if batch_size == 256:
        warmup, iters = 2, 10
    else:
        warmup, iters = 10, 30

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = np.random.rand(batch_size, 3, 64, 64).astype(np.float32)

    for _ in range(warmup):
        session.run(["logits", "cam"], {"input": x})

    lats: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        session.run(["logits", "cam"], {"input": x})
        lats.append((time.perf_counter() - t0) * 1000.0)

    res = summarize_latencies(lats, batch_size)
    res["warmup"] = warmup
    res["iters"] = iters
    return res


def compute_audit_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    classes: list[str],
) -> dict:
    num_classes = len(classes)
    label_ids = list(range(num_classes))
    preds = logits.argmax(axis=1)
    probs = softmax_np(logits)

    acc = float((preds == y_true).mean())
    macro_f1 = float(f1_score(y_true, preds, labels=label_ids, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, preds, labels=label_ids, average="macro", zero_division=0))
    per_rec = recall_score(y_true, preds, labels=label_ids, average=None, zero_division=0)
    none_fp = int(((y_true == 0) & (preds != 0)).sum())
    cal = compute_calibration_metrics(y_true, probs, num_classes, n_bins=15)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_recall": macro_rec,
        "per_class_recall": {name: float(s) for name, s in zip(classes, per_rec)},
        "none_fp_count": none_fp,
        "calibration": cal,
    }


def quantize_candidate(
    pre_onnx_path: Path,
    out_path: Path,
    cal_maps_u8: np.ndarray,
    method: CalibrationMethod,
    batch_size: int = 16,
    nodes_to_exclude: list[str] | None = None,
) -> None:
    assert len(cal_maps_u8) % batch_size == 0, (
        f"Calibration set ({len(cal_maps_u8)}) must be an exact multiple of batch_size ({batch_size})"
    )
    extra_options: dict = {
        "ActivationSymmetric": True,
        "WeightSymmetric": True,
        "QuantizeBias": False,
        "DedicatedQDQPair": True,
    }
    if method == CalibrationMethod.Entropy:
        extra_options["CalibMovingAverage"] = False

    def _run_q(opts: dict) -> None:
        reader = WaferCalibrationDataReader(cal_maps_u8, input_name="input", batch_size=batch_size)
        quantize_static(
            model_input=str(pre_onnx_path),
            model_output=str(out_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["Conv", "Gemm", "MatMul"],
            calibrate_method=method,
            nodes_to_exclude=nodes_to_exclude or [],
            extra_options=opts,
        )
        del reader

    if method == CalibrationMethod.Percentile:
        opts_pct = dict(extra_options)
        opts_pct["CalibPercentile"] = 99.99
        try:
            _run_q(opts_pct)
        except Exception as exc:
            print(f"  Note: CalibPercentile=99.99 unsupported ({exc}); falling back to default Percentile.")
            _run_q(extra_options)
    else:
        _run_q(extra_options)

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    assert_no_int32_dequant(onnx_model)
    del onnx_model
    gc.collect()


def build_trt_int8_engine(
    onnx_path: Path,
    engine_path: Path,
    rebuild: bool = False,
) -> float:
    if engine_path.exists() and not rebuild:
        size_mb = engine_path.stat().st_size / (1024 ** 2)
        print(f"Skipping existing engine: {engine_path} ({size_mb:.2f} MB)")
        return size_mb

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    try:
        if hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            )
        else:
            network = builder.create_network()
    except Exception:
        network = builder.create_network()

    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"Failed to parse {onnx_path}:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

    input_name = network.get_input(0).name
    profile = builder.create_optimization_profile()
    profile.set_shape(input_name, (1, 3, 64, 64), (32, 3, 64, 64), (256, 3, 64, 64))
    config.add_optimization_profile(profile)

    print(f"Building TensorRT 11.5 STRONGLY_TYPED INT8 engine: {engine_path.name}...")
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


def inspect_trt_layer_precisions(runner: SharedTRTRunner) -> dict:
    """Summarize fused layer precisions via EngineInspector when available."""
    summary: dict = {"available": False, "layer_counts_by_precision": {}, "num_layers": 0}
    try:
        inspector = runner.engine.create_engine_inspector()
        if inspector is None:
            return summary
        inspector.execution_context = runner.context
        info_str = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
        if not info_str:
            return summary
        info = json.loads(info_str)
        layers = info.get("Layers", [])
        counter: Counter[str] = Counter()
        for layer in layers:
            prec = str(layer.get("Metadata", "") or "")
            if "INT8" in prec.upper() or "int8" in str(layer).lower():
                if "Precision" in layer:
                    counter[str(layer["Precision"])] += 1
                else:
                    counter["INT8_or_mixed"] += 1
            elif "Precision" in layer:
                counter[str(layer["Precision"])] += 1
            else:
                # Infer from Tactics / Output types when Precision key is absent
                outs = layer.get("Outputs", [])
                if outs and isinstance(outs[0], dict) and "Format/Datatype" in outs[0]:
                    fmt = str(outs[0]["Format/Datatype"]).split()[-1]
                    counter[fmt] += 1
                else:
                    counter["unknown"] += 1
        summary = {
            "available": True,
            "num_layers": int(len(layers)),
            "layer_counts_by_precision": dict(sorted(counter.items())),
        }
        print(f"EngineInspector layers={len(layers)} | precision counts: {summary['layer_counts_by_precision']}")
    except Exception as exc:
        summary["error"] = str(exc)
        print(f"EngineInspector unavailable ({exc}); relying on engine size & latency comparison.")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrated Q/DQ INT8 PTQ + ORT/TensorRT 11.5 benchmark & test audit."
    )
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild INT8 ONNX & engine.")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for TensorRT INT8 build and benchmark.")

    device = torch.device("cuda")
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    with open(DATA_DIR / "label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)
    classes = [name for name, _ in sorted(label_map.items(), key=lambda kv: kv[1])]

    metadata = pd.read_csv(DATA_DIR / "metadata.csv")
    maps = np.load(DATA_DIR / "wafer_maps.npy", mmap_mode="r")

    train_idx = np.flatnonzero(metadata["split"].to_numpy() == "train")
    val_idx = np.flatnonzero(metadata["split"].to_numpy() == "val")
    test_idx = np.flatnonzero(metadata["split"].to_numpy() == "test")

    all_labels = metadata["label_id"].to_numpy(dtype=np.int64)
    train_labels = all_labels[train_idx]
    val_labels = np.ascontiguousarray(all_labels[val_idx])
    test_labels = np.ascontiguousarray(all_labels[test_idx])

    # 1. Leakage-free balanced calibration sets from train ONLY (exact batch multiples)
    rng = np.random.default_rng(RNG_SEED)
    cal_indices_1008: list[np.ndarray] = []
    cal_indices_288: list[np.ndarray] = []
    cal_counts: dict[str, int] = {}
    hist_counts: dict[str, int] = {}
    for cls_id, cls_name in enumerate(classes):
        cls_local = np.flatnonzero(train_labels == cls_id)
        take_full = min(MAX_CAL_PER_CLASS, len(cls_local))
        picked_full = rng.choice(cls_local, size=take_full, replace=False) if len(cls_local) > take_full else cls_local.copy()
        picked_full.sort()
        cal_indices_1008.append(train_idx[picked_full])
        cal_counts[cls_name] = int(len(picked_full))

        take_hist = min(32, len(picked_full))
        picked_hist = picked_full[:take_hist]
        cal_indices_288.append(train_idx[picked_hist])
        hist_counts[cls_name] = int(len(picked_hist))

    cal_maps_u8 = np.ascontiguousarray(maps[np.concatenate(cal_indices_1008)], dtype=np.uint8)
    cal_maps_hist_u8 = np.ascontiguousarray(maps[np.concatenate(cal_indices_288)], dtype=np.uint8)
    val_maps_u8 = np.ascontiguousarray(maps[val_idx], dtype=np.uint8)
    test_maps_u8 = np.ascontiguousarray(maps[test_idx], dtype=np.uint8)

    del maps, metadata, all_labels, train_idx, train_labels, val_idx, test_idx, cal_indices_1008, cal_indices_288
    gc.collect()

    print(
        f"Built train-only balanced calibration sets (seed={RNG_SEED}): "
        f"MinMax={len(cal_maps_u8)} (63x16), Histogram={len(cal_maps_hist_u8)} (36x8)"
    )
    for cls_name, cnt in cal_counts.items():
        print(f"  {cls_name:<10s}: {cnt} (hist subset: {hist_counts[cls_name]})")

    # 2. Static Q/DQ INT8 ONNX export & val calibration comparison
    print("\nComputing FP32 ONNX baseline on val...")
    fp32_val_logits = run_ort_predict_all(ONNX_FP32_CAM, val_maps_u8, batch_size=256)
    fp32_val_macro_f1 = float(
        f1_score(val_labels, fp32_val_logits.argmax(axis=1), average="macro", zero_division=0)
    )
    print(f"  FP32 ONNX val Macro-F1: {fp32_val_macro_f1:.4f}")

    calibration_search: list[dict] = []
    chosen_candidate: dict | None = None

    if args.rebuild or not ONNX_INT8_CAM.exists():
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_dir = Path(tmpdir)
            pre_onnx = tmp_dir / "wafer_edge_cam_pre.onnx"
            print("Running onnxruntime.quantization.quant_pre_process...")
            quant_pre_process(str(ONNX_FP32_CAM), str(pre_onnx))
            stem_conv_name = find_stem_conv_node(pre_onnx)
            cam_conv_name = find_cam_output_conv_node(pre_onnx)
            print(f"Detected stem Conv node: {stem_conv_name} | CAM output Conv node: {cam_conv_name}")

            def evaluate_cand(
                label: str,
                method: CalibrationMethod,
                cal_arr: np.ndarray,
                cal_bs: int,
                exclude: list[str] | None,
            ) -> dict | None:
                out_file = tmp_dir / f"{label}.onnx"
                print(
                    f"\nQuantizing candidate '{label}' "
                    f"(n={len(cal_arr)}, batch_size={cal_bs}, exclude={exclude or []})..."
                )
                try:
                    quantize_candidate(
                        pre_onnx,
                        out_file,
                        cal_arr,
                        method,
                        batch_size=cal_bs,
                        nodes_to_exclude=exclude,
                    )
                except Exception as exc:
                    print(f"  WARNING: '{label}' failed ({type(exc).__name__}: {exc}); skipping candidate.")
                    gc.collect()
                    return None

                val_logits = run_ort_predict_all(out_file, val_maps_u8, batch_size=256)
                val_metrics = compute_audit_metrics(val_labels, val_logits, classes)
                delta = val_metrics["macro_f1"] - fp32_val_macro_f1
                print(
                    f"  {label}: val_acc={val_metrics['accuracy']:.4f} | "
                    f"val_macro_f1={val_metrics['macro_f1']:.4f} (delta={delta:+.4f})"
                )
                return {
                    "name": label,
                    "path": out_file,
                    "calibration_method": method.name,
                    "calibration_samples": int(len(cal_arr)),
                    "calibration_batch_size": int(cal_bs),
                    "nodes_to_exclude": exclude or [],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_acc": val_metrics["accuracy"],
                    "val_macro_f1_delta_vs_fp32": delta,
                }

            # Full-graph sweep: MinMax (1008, bs=16), Entropy (288, bs=8), Percentile (288, bs=8)
            full_specs = [
                ("minmax", CalibrationMethod.MinMax, cal_maps_u8, 16),
                ("entropy", CalibrationMethod.Entropy, cal_maps_hist_u8, 8),
                ("percentile", CalibrationMethod.Percentile, cal_maps_hist_u8, 8),
            ]
            full_results: list[dict] = []
            for label, method, cal_arr, cal_bs in full_specs:
                res = evaluate_cand(label, method, cal_arr, cal_bs, None)
                if res is not None:
                    full_results.append(res)
                    calibration_search.append(res)
                gc.collect()

            if not calibration_search:
                raise RuntimeError("All INT8 calibration candidates failed.")

            best_initial = max(full_results, key=lambda c: c["val_macro_f1"])
            excl_nodes = [n for n in (stem_conv_name, cam_conv_name) if n is not None]
            if best_initial["val_macro_f1"] < fp32_val_macro_f1 - 0.005 and excl_nodes:
                top_two = sorted(full_results, key=lambda c: c["val_macro_f1"], reverse=True)[:2]
                print(
                    f"\nBest full-graph candidate dropped > 0.5% Macro-F1; "
                    f"testing excluding stem+CAM Convs ({excl_nodes}) on top {len(top_two)} calibrators..."
                )
                spec_lookup = {s[0]: s for s in full_specs}
                for prev in top_two:
                    _, method, cal_arr, cal_bs = spec_lookup[prev["name"]]
                    res = evaluate_cand(
                        f"{prev['name']}_excl_stem_cam",
                        method,
                        cal_arr,
                        cal_bs,
                        excl_nodes,
                    )
                    if res is not None:
                        calibration_search.append(res)
                    gc.collect()

            chosen_candidate = max(calibration_search, key=lambda c: c["val_macro_f1"])
            ONNX_INT8_CAM.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(chosen_candidate["path"], ONNX_INT8_CAM)
            print(
                f"\nSelected '{chosen_candidate['name']}' -> {ONNX_INT8_CAM} "
                f"({ONNX_INT8_CAM.stat().st_size / (1024**2):.2f} MB)"
            )
            # Remove non-JSON-serializable Path before saving
            for c in calibration_search:
                c.pop("path", None)
    else:
        print(f"Skipping existing INT8 ONNX: {ONNX_INT8_CAM} (pass --rebuild to overwrite).")

    int8_onnx_mb = ONNX_INT8_CAM.stat().st_size / (1024 ** 2)
    fp32_onnx_mb = ONNX_FP32_CAM.stat().st_size / (1024 ** 2)

    # 3. TensorRT 11.5 STRONGLY_TYPED INT8 build & benchmark
    print()
    int8_engine_mb = build_trt_int8_engine(ONNX_INT8_CAM, ENGINE_INT8_CAM, rebuild=args.rebuild)

    logger = trt.Logger(trt.Logger.WARNING)
    trt_int8_runner = SharedTRTRunner(ENGINE_INT8_CAM, logger, device)
    inspector_info = inspect_trt_layer_precisions(trt_int8_runner)

    print("\nBenchmarking TRT INT8 (pure GPU & end-to-end) and ORT CPU INT8...")
    trt_int8_pure: dict[str, dict] = {}
    trt_int8_e2e: dict[str, dict] = {}
    for b in (1, 32, 256):
        bk = str(b)
        trt_int8_pure[bk] = bench_trt_cuda(trt_int8_runner, b, args.warmup, args.iters)
        trt_int8_e2e[bk] = bench_e2e(trt_int8_runner, b, args.warmup, args.iters, copy_cam_d2h=False)

    ort_int8_bench: dict[str, dict] = {
        "1": bench_ort_cpu_cam(ONNX_INT8_CAM, 1),
        "256": bench_ort_cpu_cam(ONNX_INT8_CAM, 256),
    }

    # 4. Full held-out test split (17,296 wafers) audit
    print(f"\nEvaluating full held-out test split ({len(test_labels)} wafers)...")
    test_maps_gpu = torch.from_numpy(test_maps_u8).to(device)
    trt_int8_test_logits, _ = run_trt_predict(trt_int8_runner, test_maps_gpu, batch_size=256)
    ort_int8_test_logits = run_ort_predict_all(ONNX_INT8_CAM, test_maps_u8, batch_size=256)

    trt_int8_test = compute_audit_metrics(test_labels, trt_int8_test_logits, classes)
    ort_int8_test = compute_audit_metrics(test_labels, ort_int8_test_logits, classes)
    ort_vs_trt_agree = float(
        (ort_int8_test_logits.argmax(axis=1) == trt_int8_test_logits.argmax(axis=1)).mean()
    )
    ort_vs_trt_max_diff = float(np.abs(ort_int8_test_logits - trt_int8_test_logits).max())

    # Load reference FP32 / TRT FP16 results for crisp side-by-side comparison
    with open(TEST_RESULTS_JSON, "r", encoding="utf-8") as f:
        test_ref = json.load(f)
    with open(TRT_BENCH_JSON, "r", encoding="utf-8") as f:
        trt_ref = json.load(f)
    with open(E2E_BENCH_JSON, "r", encoding="utf-8") as f:
        e2e_ref = json.load(f)

    fp32_test_entry = next(m for m in test_ref["models"] if m["name"] == "baseline_calibrated_fp32")
    fp16_cam_test_entry = next(m for m in test_ref["models"] if m["name"] == "wafer_edge_cam_fp16_trt")
    fp32_cls_report = test_ref["wafer_edge_fp16_classification_report"]
    fp32_test_f1 = float(fp32_test_entry["macro_f1"])

    fp16_engine_mb = float(trt_ref["engine_sizes_mb"]["wafer_edge_cam_fp16"])
    fp16_pure = trt_ref["benchmarks"]["wafer_edge_cam"]["wafer_edge_cam_fp16"]
    fp32_ort_bench = trt_ref["benchmarks"]["wafer_edge"]["ort_cpu_fp32"]

    def fmt_rec(rec_dict: dict) -> str:
        return (
            f"{rec_dict['Scratch']*100:.1f}/{rec_dict['Donut']*100:.1f}/{rec_dict['Near-full']*100:.1f}%"
        )

    fp32_rec = {
        "Scratch": fp32_cls_report["Scratch"]["recall"],
        "Donut": fp32_cls_report["Donut"]["recall"],
        "Near-full": fp32_cls_report["Near-full"]["recall"],
    }

    rows = [
        {
            "name": "FP32 ONNX (ORT)",
            "size_mb": fp32_onnx_mb,
            "b1_p50_ms": fp32_ort_bench["1"]["p50_ms"],
            "b256_wps": fp32_ort_bench["256"]["wafers_per_sec"],
            "macro_f1": fp32_test_f1,
            "f1_delta": 0.0,
            "rec_sdn": fmt_rec(fp32_rec),
            "nll": fp32_test_entry["calibration"]["nll"],
            "none_fp": fp32_test_entry["none_fp_count"],
        },
        {
            "name": "TRT FP16 (CAM)",
            "size_mb": fp16_engine_mb,
            "b1_p50_ms": fp16_pure["1"]["p50_ms"],
            "b256_wps": fp16_pure["256"]["wafers_per_sec"],
            "macro_f1": fp16_cam_test_entry["macro_f1"],
            "f1_delta": fp16_cam_test_entry["macro_f1"] - fp32_test_f1,
            "rec_sdn": fmt_rec(fp32_rec),
            "nll": fp16_cam_test_entry["calibration"]["nll"],
            "none_fp": fp16_cam_test_entry["none_fp_count"],
        },
        {
            "name": "ORT QDQ INT8 (CPU)",
            "size_mb": int8_onnx_mb,
            "b1_p50_ms": ort_int8_bench["1"]["p50_ms"],
            "b256_wps": ort_int8_bench["256"]["wafers_per_sec"],
            "macro_f1": ort_int8_test["macro_f1"],
            "f1_delta": ort_int8_test["macro_f1"] - fp32_test_f1,
            "rec_sdn": fmt_rec(ort_int8_test["per_class_recall"]),
            "nll": ort_int8_test["calibration"]["nll"],
            "none_fp": ort_int8_test["none_fp_count"],
        },
        {
            "name": "TRT INT8 (CAM)",
            "size_mb": int8_engine_mb,
            "b1_p50_ms": trt_int8_pure["1"]["p50_ms"],
            "b256_wps": trt_int8_pure["256"]["wafers_per_sec"],
            "macro_f1": trt_int8_test["macro_f1"],
            "f1_delta": trt_int8_test["macro_f1"] - fp32_test_f1,
            "rec_sdn": fmt_rec(trt_int8_test["per_class_recall"]),
            "nll": trt_int8_test["calibration"]["nll"],
            "none_fp": trt_int8_test["none_fp_count"],
        },
    ]

    print("\n=== Side-by-Side Quantization Summary (held-out test: 17,296 wafers) ===")
    header = (
        f"{'Runtime':<20} {'Size(MB)':>8} {'b1 p50':>8} {'b256 w/s':>10} "
        f"{'Mac-F1':>7} {'ΔF1':>8} {'Scr/Don/NF Rec':>19} {'NLL':>7} {'noneFP':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['name']:<20} {r['size_mb']:>8.2f} {r['b1_p50_ms']:>8.3f} {r['b256_wps']:>10,.1f} "
            f"{r['macro_f1']:>7.4f} {r['f1_delta']:>+8.4f} {r['rec_sdn']:>19} "
            f"{r['nll']:>7.4f} {r['none_fp']:>7d}"
        )

    print(
        f"\nORT INT8 vs TRT INT8 parity on test: top-1 agree={ort_vs_trt_agree:.5f} | "
        f"max abs logit diff={ort_vs_trt_max_diff:.2e}"
    )
    print(
        f"TRT INT8 E2E b=1 p50={trt_int8_e2e['1']['p50_ms']:.3f} ms | "
        f"b=256={trt_int8_e2e['256']['wafers_per_sec']:,.1f} w/s "
        f"(vs TRT FP16 E2E b=1 p50={e2e_ref['results']['wafer_edge_cam_fp16']['1']['p50_ms']:.3f} ms)"
    )

    payload = {
        "calibration_set": {
            "split": "train",
            "seed": RNG_SEED,
            "max_per_class": MAX_CAL_PER_CLASS,
            "total_samples": int(len(cal_maps_u8)),
            "counts_by_class": cal_counts,
        },
        "fp32_val_macro_f1": fp32_val_macro_f1,
        "calibration_search": calibration_search,
        "selected_candidate": (
            {k: v for k, v in chosen_candidate.items() if k != "path"}
            if chosen_candidate is not None
            else "reused_existing"
        ),
        "model_sizes_mb": {
            "wafer_edge_cam_fp32_onnx": fp32_onnx_mb,
            "wafer_edge_cam_fp16_engine": fp16_engine_mb,
            "wafer_edge_cam_int8_onnx": int8_onnx_mb,
            "wafer_edge_cam_int8_engine": int8_engine_mb,
        },
        "trt_int8_engine_inspector": inspector_info,
        "benchmarks": {
            "trt_int8_pure_gpu": trt_int8_pure,
            "trt_int8_e2e": trt_int8_e2e,
            "ort_int8_cpu": ort_int8_bench,
        },
        "test_audit": {
            "test_samples": int(len(test_labels)),
            "fp32_calibrated_macro_f1_ref": fp32_test_f1,
            "trt_int8": trt_int8_test,
            "ort_int8": ort_int8_test,
            "ort_vs_trt_int8_top1_agreement": ort_vs_trt_agree,
            "ort_vs_trt_int8_max_abs_logit_diff": ort_vs_trt_max_diff,
        },
        "comparison_table": rows,
    }
    with open(INT8_EVAL_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved INT8 quantization audit to {INT8_EVAL_JSON}")


if __name__ == "__main__":
    main()
