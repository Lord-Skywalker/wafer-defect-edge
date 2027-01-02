# Wafer-Defect-Edge: End-to-End Semiconductor Wafer Inspection, Quantized Edge AI & SPC Yield Monitoring

[![C++17 ONNX Runtime CI](https://github.com/Lord-Skywalker/wafer-defect-edge/actions/workflows/cpp_ci.yml/badge.svg)](https://github.com/Lord-Skywalker/wafer-defect-edge/actions/workflows/cpp_ci.yml)

An offline semiconductor inspection prototype that classifies wafer maps, highlights regions behind each prediction, and routes uncertain cases to manual review. It also measures die yield by lot and evaluates statistical process control (SPC) alerts on WM-811K.

**[Read the four-page engineering case study](docs/semiconductor_engineering_case_study.pdf)** · [Run the dashboard](#offline-dashboard) · [Explore the investigation guide](docs/defect_investigation_guide.md)

| Engineering question | Result | Scope |
| --- | --- | --- |
| How well does the model distinguish nine patterns? | **0.8985 Macro-F1** with calibrated FP32 | 17,296 held-out wafers, split by manufacturing lot |
| Which pattern accounts for the most failing dies? | **Edge-Ring**, with 2,934,194 failing dies | Eight named defect patterns, excluding `none` |
| What does additional review buy? | **95 → 53 escapes** as review rises from 2.49% to 4.70% | Validation only, confidence threshold raised from 75% to 90% |
| How quickly can the model return a prediction and heatmap? | **0.752 ms median** for one prepared wafer map | TensorRT FP16 on an RTX 3050 Laptop GPU, including transfers |
| Can a small shift be detected within ten windows? | **64.5%** with EWMA vs. **25.0%** with a p-chart | Simulated two-percentage-point increase, 200 trials |

## Offline dashboard

The [Streamlit dashboard](scripts/dashboard.py) runs locally on CPU using the calibrated ONNX model and saved reports. The [standalone C++ runner](#standalone-c17-edge-runner-onnx-runtime) runs independently of Streamlit.

| View | What to explore |
| --- | --- |
| **Wafer Inspection** | Select a validation wafer by reference pattern and lot. Compare its processed 64×64 map with the masked class activation map (CAM), confidence, routing decision, and suggested checks. |
| **Yield Analytics** | Filter lots by name or sample size and compare pattern frequency, failing-die counts, and yield distributions. |
| **Process Monitoring** | Inspect saved SPC results and review workloads. Load a local C++ JSONL file to view quarantined wafers. |

From the repository root in WSL2 Ubuntu 24.04, use the prepared dataset and saved reports described under [Reproducibility](#reproducibility-wsl2-ubuntu-2404). Install Streamlit once if needed, then open [localhost:8501](http://localhost:8501).

```bash
~/wafer-venv/bin/python -m pip install streamlit==1.69.0
~/wafer-venv/bin/python -m streamlit run scripts/dashboard.py \
  --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
```

## Manufacturing analysis

### Die yield and Pareto analysis

Across **172,950 labeled wafers in 10,762 lots**, 161,948,275 dies passed and 18,305,814 failed. [Yield analysis](scripts/yield_analysis.py) counts dies on the original maps before resizing, excludes background, and divides total passing dies by total tested dies. Pooled yield was **89.844%**.

Edge-Ring contributed the most failing dies among named patterns, while Near-full had the lowest yield (**12.38%**, 149 wafers). The `none` class still contained 12,180,070 failing dies. It contributes to pooled yield but is excluded from both Pareto charts. These counts describe associations and cannot establish physical causes.

[Wafer frequency](outputs/metrics/defect_pareto.png) · [Failing-die Pareto](outputs/metrics/failing_die_pareto.png) · [Yield distributions](outputs/metrics/yield_by_class.png) · [Class totals](outputs/metrics/yield_by_class.csv) · [Lot totals](outputs/metrics/lot_yield_summary.csv)

### Defect escapes and false rejects

The [threshold sweep](scripts/defect_escape_analysis.py) used only the **17,293 validation wafers** and the FP32 ONNX model. An escape is a defective wafer automatically accepted as clean. A false reject is a clean wafer automatically flagged as defective. Wafers below the confidence threshold enter review, whose final outcomes are unknown.

| Confidence threshold | Escapes / 2,550 defective | False rejects / 14,743 clean | Manual reviews |
| --- | ---: | ---: | ---: |
| No review | 156 | 87 | 0 |
| 75% (C++ default) | 95 | 22 | 430 (2.49%) |
| 90% (validation candidate) | 53 | 6 | 812 (4.70%) |
| 99% | 7 | 0 | 1,919 (11.10%) |

With an assumed **5% review budget**, 90% minimized escapes among the thresholds tested. Compared with the default, this required 382 more reviews for 42 fewer automatic escapes and 16 fewer false rejects. Even at 99%, seven defective wafers passed automatically.

[Review trade-off chart](outputs/metrics/defect_escape_tradeoff.png) · [Full validation results](outputs/metrics/defect_escape_analysis.json)

### Root-cause investigation

The [investigation guide](docs/defect_investigation_guide.md) covers all nine classes. For an Edge-Ring prediction, compare edge and interior failure rates, then look for corresponding radial variation in post-etch measurements. WM-811K lacks the linked equipment and metrology records needed to confirm a cause.

The [report generator](scripts/generate_investigation_report.py) uses a [literature-backed knowledge base](config/defect_knowledge.json) and accepts a single record from C++ telemetry. The fixture runner uses `LOT-0001` as a placeholder. Verify lot identity before grouping records.

## Model and data

The pipeline splits WM-811K by `lotName` using stratified group folds so no manufacturing lot crosses splits. It pads each map to a square and uses max pooling on the defect mask when downsampling to 64×64 to preserve one-pixel scratches. The model receives three binary channels for background, passing dies, and failing dies.

**WaferEdgeCNN** has 1,940,073 parameters, a `3→32` stride-1 stem without max pooling, and four residual stages ending at `192 × 8 × 8`. A single `GAP → Linear(192, 9)` head converts to an equivalent `1×1` convolution for single-pass `8×8` CAM in C++ and TensorRT without backpropagation.

---

## Key Results — Locked One-Shot Test Set (`17,296` wafers)

`baseline_best.pt` was selected strictly on validation Macro-F1 (epoch `22`, val Macro-F1 `0.8836` raw → `0.9085` after `tau=1.0` bias folding). The test split was evaluated once after all modeling, calibration, and TensorRT export steps were frozen.

| Model | Acc | Macro-P | Macro-R | Macro-F1 | Weighted-F1 | `none` FP | NLL | Brier | ECE (15b) | Top-1 Agree vs. Cal FP32 | Max \|Δ logit\| |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_best.pt` (raw FP32) | 0.9740 | 0.8324 | 0.9180 | 0.8715 | 0.9748 | 259 | 0.0686 | 0.0372 | 0.0040 | — | — |
| `baseline_calibrated.pt` (`tau=1.0` FP32) | 0.9801 | 0.9049 | 0.8947 | 0.8985 | 0.9797 | 89 | 0.0537 | 0.0289 | 0.0041 | 1.00000 | 0.00 |
| `wafer_edge_fp16.engine` (TRT FP16) | 0.9801 | 0.9049 | 0.8947 | 0.8985 | 0.9797 | 89 | 0.0537 | 0.0289 | 0.0041 | 1.00000 | 1.84e-2 |
| `wafer_edge_cam_fp16.engine` (TRT FP16) | 0.9801 | 0.9051 | 0.8947 | 0.8986 | 0.9797 | 88 | 0.0537 | 0.0289 | 0.0040 | 0.99994 | 2.74e-2 |

Subtracting `tau * log(class_weights)` (`tau=1.0`, `bayes_prior_log_weight`) from the final `Linear` bias cuts `none` false positives from `259 → 89` (−65.6%), raises test Macro-F1 from `0.8715 → 0.8985` (+2.70 pts), and lowers NLL (`0.0686 → 0.0537`) and Brier (`0.0372 → 0.0289`).

### Per-Class Test Report (`wafer_edge_fp16.engine`)

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| `none` | 0.9899 | 0.9940 | 0.9919 | 14,744 |
| `Edge-Ring` | 0.9646 | 0.9866 | 0.9755 | 968 |
| `Edge-Loc` | 0.8786 | 0.8227 | 0.8498 | 519 |
| `Center` | 0.9499 | 0.9277 | 0.9387 | 429 |
| `Loc` | 0.8726 | 0.7632 | 0.8143 | 359 |
| `Scratch` | 0.8288 | 0.7731 | 0.8000 | 119 |
| `Random` | 0.8737 | 0.9540 | 0.9121 | 87 |
| `Donut` | 0.8571 | 0.9643 | 0.9076 | 56 |
| `Near-full` | 0.9286 | 0.8667 | 0.8966 | 15 |
| **Macro avg** | **0.9049** | **0.8947** | **0.8985** | **17,296** |
| **Weighted avg** | **0.9796** | **0.9801** | **0.9797** | **17,296** |

---

## Inference & Latency Benchmarks

Measured on **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)** under **WSL2 Ubuntu 24.04** (`torch 2.16.0+cu132`, `tensorrt 11.5.0.63`, `onnx 1.24.0`, `onnxruntime 1.32.0`, warmup `50`, timed `300`; ORT CPU uses `10/30` for `b=1, 32` and `2/10` for `b=256`).

![Benchmark Summary](outputs/metrics/trt_benchmark.png)

### Steady-State Pure Inference (pre-allocated GPU/CPU buffers, no H2D or `uint8→3ch`)

| Runtime | Engine Size | Batch=1 p50 (ms) | Batch=32 p50 (ms) | Batch=256 p50 (ms) | Batch=256 wafers/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ort_cpu_fp32` | — | 2.917 | 72.281 | 618.031 | 400 |
| `pytorch_fp32_cuda` | — | 3.867 | 11.820 | 98.845 | 2,580 |
| `pytorch_fp16_cuda` | — | 4.837 | 7.491 | 53.905 | 4,748 |
| `wafer_edge_fp32` (TRT) | 9.41 MB | 1.378 | 7.510 | 57.448 | 4,438 |
| `wafer_edge_tf32` (TRT) | 9.28 MB | 1.018 | 6.420 | 49.463 | 5,169 |
| `wafer_edge_fp16` (TRT) | **3.99 MB** | **0.492** | **2.183** | **15.814** | **16,185** |
| `wafer_edge_cam_fp32` (TRT) | 9.39 MB | 1.182 | 7.274 | 56.257 | 4,549 |
| `wafer_edge_cam_fp16` (TRT) | **3.99 MB** | **0.449** | **2.111** | **15.494** | **16,518** |

### Full End-to-End Synchronized Path (pinned host `uint8` → async H2D → GPU 3-ch FP16 → TRT `execute_async_v3` → async D2H → sync)

| Variant | Batch=1 p50 / p95 (ms) | Batch=32 p50 / p95 (ms) | Batch=256 p50 / p95 (ms) | Batch=256 wafers/s |
| --- | ---: | ---: | ---: | ---: |
| `wafer_edge_fp16` (logits D2H) | 0.942 / 1.690 | 2.369 / 2.672 | 15.756 / 16.061 | 16,222 |
| `wafer_edge_cam_fp16` (logits D2H) | 0.819 / 1.075 | 2.351 / 2.573 | 15.542 / 15.821 | 16,446 |
| `wafer_edge_cam_fp16_with_cam_d2h` (logits + CAM D2H) | 0.752 / 1.103 | 2.487 / 3.091 | 15.579 / 15.951 | 16,441 |

**ONNX & TensorRT parity (`val`, `17,293` wafers):** both FP32 ONNX exports matched PyTorch FP32 (`1.00000` top-1 agreement, max `|Δ logit|` `1.14e-5` on `wafer_edge.onnx`, `4.77e-6` on `wafer_edge_cam.onnx`). All 5 TensorRT engines achieved `1.00000` top-1 agreement on `val` (`wafer_edge_fp16` max `|Δ logit| = 1.82e-2`; `wafer_edge_cam_fp16` max `|Δ logit| = 2.37e-2`, max `|Δ CAM| = 7.33e-2` on 256 wafers).

---

## Explainability & Error Analysis

### Wafer-Masked Forward-Pass CAM Gallery (`val`, `wafer_edge_cam_fp16.engine`)

![Validation CAM Gallery](outputs/metrics/val_cam_gallery_v2.png)

**`Center` CAM ring finding (read-only diagnostic on `val`):** Across all `398` correctly classified `val` `Center` wafers, **99.0% (`394/398`)** had their Forward-Pass CAM peak in the outer zone (`r > 0.4R`), and only **1.0% (`4/398`)** peaked inside `r ≤ 0.4R`. Mean CAM activation was higher on passing dies (`11.91`) than on defect dies (`10.84`). Because the model has a wide receptive field at `8×8`, it uses the intact ring of passing outer dies as a shortcut to separate `Center` from `Near-full` rather than placing the peak on the center cluster itself.

### Test Confusion Matrix & Top-9 Highest-Confidence Misclassifications

![Test Confusion Matrix](outputs/metrics/test_cm.png)

![Test Failure-Mode Gallery](outputs/metrics/test_errors.png)

**8 of the 9** highest-confidence test misclassifications are sparse/ambiguous defect maps predicted as `none` (`4 × Loc`, `2 × Edge-Loc`, `1 × Center`, `1 × Scratch` → `none`, all `p > 99.4%`). The remaining error is a `none → Edge-Loc` case (`p = 99.4%`).

---

## SPC Lot-Level Defect-Rate Drift Monitoring

The monitor averages `1 − P(none)` across each lot. This estimates wafer defect prevalence separately from measured die yield. The analysis sorts lot identifiers, so the sequence does not establish production chronology. The detection trials below use simulated shifts.

![SPC Drift Monitor v2](outputs/metrics/spc_drift_monitor_v2.png)

- **Real `lot_name` overdispersion:** `val` has `1,074` lots (`702` with `n ≥ 10`, median `23`, mean `16.1`, max `25`); `test` has `1,077` lots (`706` with `n ≥ 10`, median `23`, mean `16.1`, max `25`). Real fab lots violate i.i.d. assumptions due to between-lot clustering (`mean(z²) = 10.79`, global `std(z) = 3.24` on `val`).
- **Laney $p'$-chart behavior:** `val`-calibrated moving-range `sigma_z = 1.125` (`MR/1.128`) is substantially smaller than global `std(z) = 3.244` because contiguous runs of `0%` (or `100%`) defect lots suppress moving ranges. Both naive binomial and Laney $p'$-charts clipped LCL to `0%` and produced the same upper out-of-control rate (`7.93%`) on held-out `test` lots (`n ≥ 10`).

### Stationary `n = 200` Window Monte Carlo (`200` trials, `max_windows = 100`, val-derived limits)

Baseline `p_bar_val = 14.59%`, p-chart `UCL = 22.08%`, EWMA `λ = 0.3`, `L = 3.0`. Note that the capped in-control `ARL_0` (`93.8` windows) reflects the finite `max_windows = 100` simulation cap; empirical per-window false-alarm rates are `0.160%` (p-chart, `1/FAR ≈ 625`) and `0.145%` (EWMA, `1/FAR ≈ 690`).

| Shift (`Edge-Ring`/`Scratch`) | Target Rate | p-chart `ARL_1` (mean / med) | p-chart ≤ 10w | EWMA `ARL_1` (mean / med) | EWMA ≤ 10w |
| --- | ---: | ---: | ---: | ---: | ---: |
| `+0%` (in-control) | 14.59% | `ARL_0` 93.8 (capped) | — | `ARL_0` 93.8 (capped) | — |
| `+2%` | 16.59% | 31.3 / 24.0 | 25.0% | **10.0 / 8.0** | **64.5%** |
| `+5%` | 19.59% | 4.2 / 3.0 | 93.5% | **2.5 / 2.0** | **100.0%** |
| `+10%` | 24.59% | 1.2 / 1.0 | 100.0% | **1.2 / 1.0** | **100.0%** |

---

## Engineering Log / Lessons Learned

1. **`BatchNorm2d` running-stat drift during `eval()`:** Early raw `eval()` accuracy collapsed sharply (e.g., `0.492` at epoch 2 in `raw_val_acc`) because batch-level variance under D4 augmentation and class-imbalanced weighting drifted the EMA buffers. Adding exact cumulative FP32 `recalibrate_bn` (`momentum=None` over a fixed unaugmented 20,480-sample `train` subset) before validation and checkpointing stabilized validation accuracy and Macro-F1 immediately.
2. **GPU-resident training speedup:** Moving `train` and `val` `uint8` maps onto GPU once, switching to `channels_last` with `cudnn.benchmark = True`, replacing the masked `D4` loop (which caused 8 GPU→CPU syncs/batch) with three vectorized `torch.where` ops, and accumulating loss in a GPU `float64` scalar cut epoch time to ~83 s on an RTX 3050 Laptop GPU.
3. **TensorRT 11.5 strongly-typed API:** TensorRT 11.5 removes legacy `BuilderFlag.FP16` and `IInt8EntropyCalibrator2` APIs. FP16 engines are built cleanly by fusing `Conv2d + BatchNorm2d` pairs in FP32 (`fuse_conv_bn_eval`, verified `< 1e-4`), exporting self-contained inline-weight FP16 ONNX graphs (opset `18`), reading tensor I/O metadata dynamically, and executing via `execute_async_v3`.

---

## Calibrated INT8 Post-Training Quantization

`scripts/quantize_and_bench_int8.py` runs leakage-free, balanced `train`-only calibration (`1,008` wafers for `MinMax`; `288` wafers = `32/class` for `Entropy` / `Percentile 99.99%`, zero `val`/`test` leakage) using TensorRT 11.5 `STRONGLY_TYPED`-compatible symmetric signed `Q/DQ` (`QuantizeBias=False`, `DedicatedQDQPair=True`). Full results are saved in [int8_quant_eval.json](outputs/metrics/int8_quant_eval.json).

- **Sensitive-layer finding:** Full-graph INT8 dropped `val` Macro-F1 by `-1.34%` to `-1.85%`. Keeping only the two boundary layers in FP32 (the 3-channel binary stem `node_Conv_295` and final CAM head `node_Conv_334`) with `99.99%` Percentile calibration recovered full accuracy.

### Held-Out Test Comparison (`17,296` wafers)

| Runtime | Size (MB) | b=1 p50 (ms) | b=256 (wafers/s) | Macro-F1 (Δ vs. FP32) | Scr / Don / NF Recall | NLL | `none` FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 ONNX (ORT) | 7.48 | 2.917 | 400.3 | 0.8985 (ref) | 77.3 / 96.4 / 86.7% | 0.0537 | 89 |
| TRT FP16 (CAM) | 3.99 | **0.449** (0.819 E2E) | 16,517.7 | 0.8986 (+0.0001) | 77.3 / 96.4 / 86.7% | 0.0537 | 88 |
| ORT QDQ INT8 (CPU) | **1.98** (3.8× smaller) | 6.339 (C++) | 170.4 (C++) | **0.8987** (+0.0002) | 76.5 / 96.4 / 86.7% | 0.0538 | **78** |
| TRT INT8 (CAM) | 2.91 | 1.690 (0.911 E2E) | **21,985.4** (21,539.6 E2E, +33% vs. FP16) | 0.8978 (−0.0007) | 77.3 / 96.4 / 86.7% | **0.0536** | 87 |

> **Hardware note:** At `b=1` on GPU, FP16 wins latency because execution is launch/memory-bound and INT8 pays fixed Q/DQ overhead; at `b=256`, compute dominates and TensorRT INT8 pulls ahead by **+33%** (`21,985.4` vs. `16,517.7` w/s). On x86 CPUs without AVX-512 VNNI, Q/DQ INT8 runs slower than AVX2 FP32 despite the `3.8×` model size reduction.

---

## Standalone C++17 Edge Runner (ONNX Runtime)

A zero-Python, zero-PyTorch native C++17 binary (`cpp/src/main.cpp`, `cpp/CMakeLists.txt`) reads raw `(B, 64, 64)` `uint8` wafer maps, performs the exact `to_3ch_binary` encoding in C++, and executes `outputs/onnx/wafer_edge_cam.onnx` (`7.48 MB`, FP32) or `outputs/onnx/wafer_edge_cam_int8.onnx` (`1.98 MB`, Q/DQ INT8) directly via ONNX Runtime (`CPUExecutionProvider`).

- **Fixture parity (`cpp/fixtures/test_9wafers.bin`, 9 held-out `test` wafers, one per class):** `9/9` top-1 match, `0.00e+00` max logit diff, and `0.00e+00` max CAM diff vs. Python ONNX Runtime.
- **JSONL telemetry & quarantine routing:**
  - `--quarantine-thresh <float>` (default `0.75`): routes wafers with top-1 calibrated confidence below threshold to `quarantined: true` for human-in-the-loop review.
  - `--telemetry-out <path>`: writes one compact JSON object per wafer (`wafer_idx`, `lot_id`, `pred_class`, `confidence`, `latency_ms`, `quarantined`, `cam_peak`), omitting `cam_8x8` on auto-accepted clean (`none`) wafers (`~136`-byte payload) and attaching `cam_8x8` only for defective or quarantined wafers.
  - `--skip-diff-check`: verifies 100% top-1 agreement (`Pred == True`) without enforcing the `1e-4` FP32 reference logit/CAM tolerance, allowing the same fixture to verify `wafer_edge_cam_int8.onnx`.

| Batch | p50 (ms) | p95 (ms) | p99 (ms) | wafers/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.263 | 6.567 | 7.106 | 230.8 |
| 32 | 100.372 | — | — | 321.5 |
| 256 | 567.664 | — | — | 444.1 |

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-1.32.0
cmake --build cpp/build --parallel
./cpp/build/wafer_infer --model outputs/onnx/wafer_edge_cam.onnx --fixture cpp/fixtures/test_9wafers.bin --bench
```

To generate a local dashboard queue and print investigation notes for the first record, run the following from the repository root in WSL2 after building the runner.

```bash
./cpp/build/wafer_infer --model outputs/onnx/wafer_edge_cam.onnx \
  --fixture cpp/fixtures/test_9wafers.bin --telemetry-out telemetry.jsonl
~/wafer-venv/bin/python scripts/generate_investigation_report.py telemetry.jsonl --line 1
```

### Offline Multi-Stage Edge Container (`Dockerfile`)

```bash
docker build -t wafer-edge .
docker run --rm --network none wafer-edge
```

The 2-stage `ubuntu:24.04` image compiles `wafer_infer` in the builder stage and ships a minimal runtime containing only `libonnxruntime.so*`, `/app/wafer_infer`, both FP32 & INT8 ONNX models, and `test_9wafers.bin` (zero compiler, Python, or PyTorch). `.github/workflows/cpp_ci.yml` verifies both native C++ (FP32 parity + INT8 top-1 + JSONL telemetry validation) and `--network none` offline Docker execution on every push and pull request to `main`.

---

## Reproducibility (WSL2 Ubuntu 24.04)

**Dashboard and analysis.** Place the WM-811K pickle at `data/LSWMD.pkl`. Run preparation once to generate the validation inputs under `data/processed/`. The next two commands regenerate the yield and review reports using the original maps and the included FP32 ONNX model, respectively. The dashboard reads the saved SPC report and chart directly.

```bash
cd /mnt/d/agy2-projects/wafer-defect-edge
~/wafer-venv/bin/python scripts/prepare_data.py
~/wafer-venv/bin/python scripts/yield_analysis.py
~/wafer-venv/bin/python scripts/defect_escape_analysis.py --max-review-pct 5
```

**Training and GPU benchmarks.** To reproduce the model and SPC pipeline after preparation, use the CUDA and TensorRT environment described above.

```bash
cd /mnt/d/agy2-projects/wafer-defect-edge
~/wafer-venv/bin/python scripts/train_baseline.py
~/wafer-venv/bin/python scripts/calibrate_and_export.py
~/wafer-venv/bin/python scripts/build_and_bench_trt.py
~/wafer-venv/bin/python scripts/eval_e2e_and_visuals.py
~/wafer-venv/bin/python scripts/final_eval_and_spc.py
~/wafer-venv/bin/python scripts/fix_spc_monitor.py
~/wafer-venv/bin/python scripts/quantize_and_bench_int8.py
```

Core WSL2 packages are pinned in [requirements-wsl.txt](requirements-wsl.txt). Install ONNX Runtime separately for CPU inference (`onnxruntime==1.32.0` in the benchmarks) and Streamlit for the dashboard. All ML, training, and evaluation commands use `~/wafer-venv/bin/python` in WSL2 (see [AGENTS.md](AGENTS.md)).
