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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_e2e_and_visuals import SharedTRTRunner, softmax_np
from final_eval_and_spc import run_ewma, run_trt_predict

DATA_DIR = Path("data/processed")
ENGINE_CLS_FP16 = Path("outputs/trt/wafer_edge_fp16.engine")
METRICS_DIR = Path("outputs/metrics")
SPC_CHART_V2_PATH = METRICS_DIR / "spc_drift_monitor_v2.png"
SPC_REPORT_V2_PATH = METRICS_DIR / "spc_report_v2.json"

MIN_LOT_SIZE = 10
WINDOW_SIZE = 200
NUM_TRIALS = 200
MAX_WINDOWS = 100
EWMA_LAMBDA = 0.3
EWMA_L = 3.0
RNG_SEED = 42


def lot_size_stats(sizes: np.ndarray) -> dict:
    return {
        "min": int(sizes.min()),
        "median": float(np.median(sizes)),
        "mean": float(sizes.mean()),
        "p95": float(np.percentile(sizes, 95)),
        "max": int(sizes.max()),
    }


def aggregate_lots(metadata: pd.DataFrame, defect_prob: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.DataFrame(
        {
            "lot_name": metadata["lot_name"].astype(str).to_numpy(),
            "p_defect": defect_prob.astype(np.float64),
        }
    )
    all_lots = (
        df.groupby("lot_name", sort=True)
        .agg(n=("p_defect", "size"), defect_rate=("p_defect", "mean"))
        .reset_index()
    )
    filtered = all_lots.loc[all_lots["n"] >= MIN_LOT_SIZE].reset_index(drop=True)
    return all_lots, filtered


def sample_window_mean(
    rng: np.random.Generator,
    defect_probs_pool: np.ndarray,
    none_probs_pool: np.ndarray,
    target_p: float,
    window_size: int,
) -> float:
    n_def = int(rng.binomial(window_size, float(np.clip(target_p, 0.0, 1.0))))
    n_none = window_size - n_def
    s = 0.0
    if n_def > 0:
        s += float(defect_probs_pool[rng.integers(0, len(defect_probs_pool), size=n_def)].sum())
    if n_none > 0:
        s += float(none_probs_pool[rng.integers(0, len(none_probs_pool), size=n_none)].sum())
    return s / window_size


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    device = torch.device("cuda")
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    with open(DATA_DIR / "label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)

    metadata = pd.read_csv(DATA_DIR / "metadata.csv")
    maps = np.load(DATA_DIR / "wafer_maps.npy")

    val_idx = np.flatnonzero(metadata["split"].to_numpy() == "val")
    test_idx = np.flatnonzero(metadata["split"].to_numpy() == "test")

    meta_val = metadata.iloc[val_idx].reset_index(drop=True)
    meta_test = metadata.iloc[test_idx].reset_index(drop=True)
    test_labels = meta_test["label_id"].to_numpy(dtype=np.int64)

    val_maps_gpu = torch.from_numpy(np.ascontiguousarray(maps[val_idx])).to(device)
    test_maps_gpu = torch.from_numpy(np.ascontiguousarray(maps[test_idx])).to(device)
    del maps, metadata

    logger = trt.Logger(trt.Logger.WARNING)
    cls_runner = SharedTRTRunner(ENGINE_CLS_FP16, logger, device)

    val_logits, _ = run_trt_predict(cls_runner, val_maps_gpu, batch_size=256)
    test_logits, _ = run_trt_predict(cls_runner, test_maps_gpu, batch_size=256)

    val_probs = softmax_np(val_logits)
    test_probs = softmax_np(test_logits)

    none_id = int(label_map["none"])
    val_def_prob = 1.0 - val_probs[:, none_id]
    test_def_prob = 1.0 - test_probs[:, none_id]

    # 1. Real-lot overdispersion diagnosis & Laney p'-chart (val-calibrated)
    val_all_lots, val_filt_lots = aggregate_lots(meta_val, val_def_prob)
    test_all_lots, test_filt_lots = aggregate_lots(meta_test, test_def_prob)

    p_bar_val = float(val_def_prob.mean())
    val_n = val_filt_lots["n"].to_numpy(dtype=np.float64)
    val_r = val_filt_lots["defect_rate"].to_numpy(dtype=np.float64)
    val_sigma_binom = np.sqrt(p_bar_val * (1.0 - p_bar_val) / val_n)
    val_z = (val_r - p_bar_val) / val_sigma_binom

    mr_val = np.abs(np.diff(val_z))
    sigma_z_mr = float(mr_val.mean() / 1.128) if len(mr_val) > 0 else float("nan")
    sigma_z_std = float(np.std(val_z, ddof=1)) if len(val_z) > 1 else 1.0
    sigma_z = sigma_z_mr if np.isfinite(sigma_z_mr) and sigma_z_mr > 0 else sigma_z_std

    print("=== Real-Lot Overdispersion Diagnosis (val-calibrated, real lot_name) ===")
    print(f"  Val lots (all / n>={MIN_LOT_SIZE}): {len(val_all_lots)} / {len(val_filt_lots)}")
    print(f"  Val lot sizes (all): {lot_size_stats(val_all_lots['n'].to_numpy())}")
    print(f"  Test lots (all / n>={MIN_LOT_SIZE}): {len(test_all_lots)} / {len(test_filt_lots)}")
    print(f"  Test lot sizes (all): {lot_size_stats(test_all_lots['n'].to_numpy())}")
    print(f"  Val baseline p_bar: {p_bar_val:.5f} ({p_bar_val * 100:.2f}%)")
    print(f"  Laney sigma_z (MR/1.128): {sigma_z_mr:.3f} | std(z) fallback: {sigma_z_std:.3f} | used: {sigma_z:.3f}")
    print("  Note: Real fab lots violate i.i.d. assumptions due to between-lot clustering.")

    test_n = test_filt_lots["n"].to_numpy(dtype=np.float64)
    test_r = test_filt_lots["defect_rate"].to_numpy(dtype=np.float64)
    test_sigma_binom = np.sqrt(p_bar_val * (1.0 - p_bar_val) / test_n)
    test_z = (test_r - p_bar_val) / test_sigma_binom

    naive_ucl = np.clip(p_bar_val + 3.0 * test_sigma_binom, 0.0, 1.0)
    naive_lcl = np.clip(p_bar_val - 3.0 * test_sigma_binom, 0.0, 1.0)
    laney_ucl = np.clip(p_bar_val + 3.0 * sigma_z * test_sigma_binom, 0.0, 1.0)
    laney_lcl = np.clip(p_bar_val - 3.0 * sigma_z * test_sigma_binom, 0.0, 1.0)

    naive_ooc_upper = float((test_r > naive_ucl).mean())
    naive_ooc_both = float(((test_r > naive_ucl) | (test_r < naive_lcl)).mean())
    laney_ooc_upper = float((test_r > laney_ucl).mean())
    laney_ooc_both = float(((test_r > laney_ucl) | (test_r < laney_lcl)).mean())
    mean_overdisp_ratio = float(np.mean(test_z ** 2))

    print(
        f"  Naive p-chart OOC on test (n>={MIN_LOT_SIZE}): upper={naive_ooc_upper * 100:.2f}%, "
        f"two-sided={naive_ooc_both * 100:.2f}%"
    )
    print(
        f"  Laney p'-chart OOC on test (n>={MIN_LOT_SIZE}): upper={laney_ooc_upper * 100:.2f}%, "
        f"two-sided={laney_ooc_both * 100:.2f}%"
    )
    print(f"  Test mean overdispersion ratio mean(z^2): {mean_overdisp_ratio:.2f}")

    # 2. Stationary Monte Carlo excursion detection (n=200 wafer windows, val-derived limits)
    rng = np.random.default_rng(RNG_SEED)
    sigma_200 = float(np.sqrt(p_bar_val * (1.0 - p_bar_val) / WINDOW_SIZE))
    p_ucl_200 = float(min(1.0, p_bar_val + 3.0 * sigma_200))
    _, ewma_ucl_seq, _ = run_ewma(
        np.full(MAX_WINDOWS, p_bar_val), p_bar_val, n_ref=float(WINDOW_SIZE), lam=EWMA_LAMBDA, L=EWMA_L
    )

    none_pool = test_def_prob[test_labels == none_id]
    excursion_ids = [label_map["Edge-Ring"], label_map["Scratch"]]
    excursion_pool = test_def_prob[np.isin(test_labels, excursion_ids)]

    # In-control (+0%) Monte Carlo across NUM_TRIALS x MAX_WINDOWS
    ic_alerts_p = 0
    ic_alerts_ewma = 0
    ic_total = NUM_TRIALS * MAX_WINDOWS
    ic_arl0_p: list[int] = []
    ic_arl0_ewma: list[int] = []

    for _ in range(NUM_TRIALS):
        draws = test_def_prob[rng.integers(0, len(test_def_prob), size=(MAX_WINDOWS, WINDOW_SIZE))].mean(axis=1)
        z, ucl_e, _ = run_ewma(draws, p_bar_val, n_ref=float(WINDOW_SIZE), lam=EWMA_LAMBDA, L=EWMA_L)
        ap = draws > p_ucl_200
        ae = z > ucl_e
        ic_alerts_p += int(ap.sum())
        ic_alerts_ewma += int(ae.sum())
        hp = np.flatnonzero(ap)
        he = np.flatnonzero(ae)
        ic_arl0_p.append(int(hp[0] + 1) if len(hp) > 0 else MAX_WINDOWS)
        ic_arl0_ewma.append(int(he[0] + 1) if len(he) > 0 else MAX_WINDOWS)

    ic_far_p = float(ic_alerts_p / ic_total)
    ic_far_ewma = float(ic_alerts_ewma / ic_total)
    mc_results: dict[str, dict] = {
        "in_control_0pct": {
            "p_chart_per_window_far": ic_far_p,
            "ewma_per_window_far": ic_far_ewma,
            "p_chart_mean_arl0_capped": float(np.mean(ic_arl0_p)),
            "ewma_mean_arl0_capped": float(np.mean(ic_arl0_ewma)),
            "p_chart_inv_far_arl0": float(1.0 / ic_far_p) if ic_far_p > 0 else None,
            "ewma_inv_far_arl0": float(1.0 / ic_far_ewma) if ic_far_ewma > 0 else None,
        }
    }

    print("\n=== Stationary Monte Carlo SPC (200 trials, n=200 windows, val-derived limits) ===")
    print(
        f"  +0% in-control | p-chart FAR={ic_far_p * 100:.2f}% (capped ARL_0={np.mean(ic_arl0_p):.1f}) | "
        f"EWMA FAR={ic_far_ewma * 100:.2f}% (capped ARL_0={np.mean(ic_arl0_ewma):.1f})"
    )

    for delta in (0.02, 0.05, 0.10):
        target_p = float(np.clip(p_bar_val + delta, 0.0, 1.0))
        lags_p: list[int] = []
        lags_ewma: list[int] = []

        for _ in range(NUM_TRIALS):
            seq = np.array(
                [
                    sample_window_mean(rng, excursion_pool, none_pool, target_p, WINDOW_SIZE)
                    for _ in range(MAX_WINDOWS)
                ],
                dtype=np.float64,
            )
            z, ucl_e, _ = run_ewma(seq, p_bar_val, n_ref=float(WINDOW_SIZE), lam=EWMA_LAMBDA, L=EWMA_L)
            hp = np.flatnonzero(seq > p_ucl_200)
            he = np.flatnonzero(z > ucl_e)
            lags_p.append(int(hp[0] + 1) if len(hp) > 0 else MAX_WINDOWS)
            lags_ewma.append(int(he[0] + 1) if len(he) > 0 else MAX_WINDOWS)

        arr_p = np.asarray(lags_p, dtype=np.float64)
        arr_e = np.asarray(lags_ewma, dtype=np.float64)
        key = f"shift_plus_{int(round(delta * 100))}pct"
        mc_results[key] = {
            "delta": delta,
            "target_defect_rate": target_p,
            "p_chart": {
                "mean_arl1": float(arr_p.mean()),
                "median_arl1": float(np.median(arr_p)),
                "frac_detected_within_10": float((arr_p <= 10).mean()),
            },
            "ewma": {
                "mean_arl1": float(arr_e.mean()),
                "median_arl1": float(np.median(arr_e)),
                "frac_detected_within_10": float((arr_e <= 10).mean()),
            },
        }
        print(
            f"  +{int(round(delta * 100)):2d}% shift     | "
            f"p-chart ARL_1 mean={arr_p.mean():4.1f}, med={np.median(arr_p):4.1f}, <=10w={(arr_p<=10).mean()*100:5.1f}% | "
            f"EWMA ARL_1 mean={arr_e.mean():4.1f}, med={np.median(arr_e):4.1f}, <=10w={(arr_e<=10).mean()*100:5.1f}%"
        )

    # 3. Clean 2-panel dark-themed figure
    rep_rng = np.random.default_rng(RNG_SEED + 1)
    rep_base = test_def_prob[rep_rng.integers(0, len(test_def_prob), size=(30, WINDOW_SIZE))].mean(axis=1)
    rep_s5 = np.array(
        [sample_window_mean(rep_rng, excursion_pool, none_pool, p_bar_val + 0.05, WINDOW_SIZE) for _ in range(20)]
    )
    rep_s10 = np.array(
        [sample_window_mean(rep_rng, excursion_pool, none_pool, p_bar_val + 0.10, WINDOW_SIZE) for _ in range(20)]
    )
    rep_seq = np.concatenate([rep_base, rep_s5, rep_s10])
    rep_z, rep_ewma_ucl, _ = run_ewma(rep_seq, p_bar_val, n_ref=float(WINDOW_SIZE), lam=EWMA_LAMBDA, L=EWMA_L)
    rep_alerts = rep_z > rep_ewma_ucl

    bg_fig = "#16191f"
    bg_ax = "#1f242d"
    fg = "#eceff4"
    grid_c = "#2e3542"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 8.5), facecolor=bg_fig)
    for ax in (ax1, ax2):
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=fg, labelsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#434c5e")
        ax.grid(axis="y", color=grid_c, linestyle="--", linewidth=0.7, alpha=0.8)

    show_n = min(120, len(test_filt_lots))
    x1 = np.arange(1, show_n + 1)
    ax1.plot(x1, test_r[:show_n] * 100, color="#7a9bb8", alpha=0.72, linewidth=1.05, label="Real test lot defect rate")
    ax1.axhline(p_bar_val * 100, color="#eceff4", linestyle=":", linewidth=1.2, label=f"Val baseline p̄ = {p_bar_val * 100:.2f}%")
    ax1.plot(
        x1, naive_ucl[:show_n] * 100,
        color="#c85a64", linestyle="--", linewidth=1.3, alpha=0.9,
        label=f"Naive binomial UCL (OOC: {naive_ooc_upper * 100:.1f}%)"
    )
    ax1.plot(
        x1, laney_ucl[:show_n] * 100,
        color="#ff9f1c", linestyle="-", linewidth=1.8,
        label=f"Laney p'-chart UCL, σ_z={sigma_z:.2f} (OOC: {laney_ooc_upper * 100:.1f}%)"
    )
    ax1.set_title(
        f"Real Fab Test Lots (n >= {MIN_LOT_SIZE}, showing {show_n}/{len(test_filt_lots)})  |  "
        f"Overdispersion σ_z = {sigma_z:.2f}  |  Upper OOC: Naive={naive_ooc_upper * 100:.1f}% vs Laney={laney_ooc_upper * 100:.1f}%",
        color=fg, fontsize=10.8, pad=8,
    )
    ax1.set_ylabel("Defect rate (%)", color=fg, fontsize=10)
    ax1.legend(loc="upper right", facecolor="#16191f", edgecolor="#434c5e", labelcolor=fg, fontsize=8.5, ncol=2)

    x2 = np.arange(1, len(rep_seq) + 1)
    ax2.axvspan(30.5, 50.5, color="#ff9f1c", alpha=0.10, label="+5% Edge-Ring/Scratch shift")
    ax2.axvspan(50.5, 70.5, color="#e63946", alpha=0.13, label="+10% Edge-Ring/Scratch shift")
    ax2.plot(x2, rep_seq * 100, color="#7a9bb8", alpha=0.55, linewidth=1.0, marker="o", markersize=3, label="Window defect rate (n=200)")
    ax2.plot(x2, rep_z * 100, color="#2ec4b6", linewidth=2.2, label="EWMA (λ=0.3)")
    ax2.axhline(p_bar_val * 100, color="#eceff4", linestyle=":", linewidth=1.2)
    ax2.plot(x2, rep_ewma_ucl * 100, color="#ff9f1c", linestyle="--", linewidth=1.5, label="EWMA UCL (val-derived, L=3.0)")
    post_alerts = rep_alerts & (x2 >= 31)
    if post_alerts.any():
        ax2.scatter(x2[post_alerts], rep_z[post_alerts] * 100, color="#e63946", s=38, zorder=5, label="Post-shift alert")

    m2 = mc_results["shift_plus_2pct"]["ewma"]["median_arl1"]
    m5 = mc_results["shift_plus_5pct"]["ewma"]["median_arl1"]
    m10 = mc_results["shift_plus_10pct"]["ewma"]["median_arl1"]
    ax2.set_title(
        f"Stationary n=200 Window Excursion Demo  |  "
        f"200-trial EWMA median ARL_1: +2% → {m2:.1f}w, +5% → {m5:.1f}w, +10% → {m10:.1f}w",
        color=fg, fontsize=10.8, pad=8,
    )
    ax2.set_xlabel("Inspection window index (n = 200 wafers/window)", color=fg, fontsize=10)
    ax2.set_ylabel("Defect rate (%)", color=fg, fontsize=10)
    ax2.legend(loc="upper left", facecolor="#16191f", edgecolor="#434c5e", labelcolor=fg, fontsize=8.3, ncol=3)

    fig.suptitle(
        "SPC Drift Monitor v2: Laney p'-Chart & Stationary Monte Carlo Excursion Detection",
        color=fg, fontsize=13.5, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(SPC_CHART_V2_PATH, dpi=150, facecolor=bg_fig)
    plt.close(fig)
    print(f"\nSaved SPC v2 chart to {SPC_CHART_V2_PATH}")

    report = {
        "lot_grouping_mode": "real_lot_name",
        "min_lot_size_filter": MIN_LOT_SIZE,
        "iid_note": "Real fab lots violate i.i.d. assumptions due to between-lot clustering.",
        "val_lots": {
            "total_lots": int(len(val_all_lots)),
            "filtered_lots_ge_10": int(len(val_filt_lots)),
            "size_stats_all": lot_size_stats(val_all_lots["n"].to_numpy()),
            "p_bar_val": p_bar_val,
            "sigma_z_mr_div_1_128": sigma_z_mr,
            "sigma_z_std_fallback": sigma_z_std,
            "sigma_z_used": sigma_z,
        },
        "test_lots": {
            "total_lots": int(len(test_all_lots)),
            "filtered_lots_ge_10": int(len(test_filt_lots)),
            "size_stats_all": lot_size_stats(test_all_lots["n"].to_numpy()),
            "mean_overdispersion_ratio_z2": mean_overdisp_ratio,
            "naive_binomial_p_chart": {
                "ooc_upper_rate": naive_ooc_upper,
                "ooc_two_sided_rate": naive_ooc_both,
            },
            "laney_p_prime_chart": {
                "ooc_upper_rate": laney_ooc_upper,
                "ooc_two_sided_rate": laney_ooc_both,
            },
        },
        "stationary_monte_carlo": {
            "num_trials": NUM_TRIALS,
            "window_size": WINDOW_SIZE,
            "max_windows": MAX_WINDOWS,
            "rng_seed": RNG_SEED,
            "ewma_params": {"lambda": EWMA_LAMBDA, "L": EWMA_L},
            "p_chart_ucl_200": p_ucl_200,
            "results": mc_results,
        },
    }
    with open(SPC_REPORT_V2_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved SPC v2 report to {SPC_REPORT_V2_PATH}")


if __name__ == "__main__":
    main()
