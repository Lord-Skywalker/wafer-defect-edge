"""Descriptive die yield on labeled WM-811K maps, before any resizing."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare_data import CLASSES, DATA_PATH, extract_label, load_dataset, pad_to_square

OUT_DIR = Path("outputs/metrics")


def count_dies(wafer_map):
    square = pad_to_square(np.asarray(wafer_map))
    background, passed, failed = (np.count_nonzero(square == v) for v in range(3))
    if background + passed + failed != square.size or passed + failed == 0:
        raise ValueError("Expected a 0/1/2 wafer map with at least one tested die")
    return passed, failed


def wafer_counts():
    raw = load_dataset(DATA_PATH)
    labels = raw["failureType"].map(extract_label)
    labeled = raw.loc[labels.isin(CLASSES), ["lotName", "waferMap"]]
    counts = pd.DataFrame(
        [count_dies(w) for w in labeled["waferMap"]],
        columns=["passing_dies", "failing_dies"],
    )
    counts["lot_name"] = labeled["lotName"].astype(str).str.strip().to_numpy()
    counts["pattern"] = labels.loc[labeled.index].to_numpy()
    return counts


def yield_pct(frame):
    return 100 * frame.passing_dies / (frame.passing_dies + frame.failing_dies)


def summarize(wafers, key):
    totals = wafers.groupby(key).agg(
        wafers=("pattern", "size"),
        passing_dies=("passing_dies", "sum"),
        failing_dies=("failing_dies", "sum"),
    )
    # Pool die counts so larger wafers contribute proportionally.
    totals["die_yield_pct"] = yield_pct(totals)
    return totals


def plot_yield(wafers):
    yields = yield_pct(wafers)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ax.boxplot([yields[wafers.pattern == c] for c in CLASSES], showfliers=False)
    ax.set_xticks(range(1, len(CLASSES) + 1), CLASSES)
    ax.set(title="Wafer yield by pattern  •  Outliers hidden", ylabel="Passing dies (%)")
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(OUT_DIR / "yield_by_class.png", dpi=150)
    plt.close(fig)


def plot_pareto(values, title, filename):
    values = values.sort_values(ascending=False)
    cumulative = 100 * values.cumsum() / values.sum()
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    bars = ax.bar(values.index, values, color="#247b93")
    ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=3)
    ax.set(title=f"{title} by pattern  •  Excludes 'none'", ylabel=title)
    ax.set_ylim(0, values.max() * 1.18)
    ax.ticklabel_format(axis="y", style="plain")
    right = ax.twinx()
    right.plot(values.index, cumulative, "o-", color="#c45120")
    right.set(ylim=(0, 105), ylabel="Cumulative share (%)")
    fig.savefig(OUT_DIR / filename, dpi=150)
    plt.close(fig)


def main():
    wafers = wafer_counts()
    classes = summarize(wafers, "pattern").loc[CLASSES]
    lots = summarize(wafers, "lot_name").sort_values("die_yield_pct")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    classes.to_csv(OUT_DIR / "yield_by_class.csv", float_format="%.6f")
    lots.to_csv(OUT_DIR / "lot_yield_summary.csv", float_format="%.6f")
    plot_yield(wafers)
    # Observed counts on pattern-labeled wafers do not establish causality.
    defects = classes.drop("none")
    plot_pareto(defects.wafers, "Wafers", "defect_pareto.png")
    plot_pareto(defects.failing_dies, "Failing dies", "failing_die_pareto.png")
    print(classes.round(3))
    print(f"\n{len(wafers):,} labeled wafers, {len(lots):,} lots, "
          f"pooled die yield {yield_pct(classes.sum()):.3f}%")


if __name__ == "__main__":
    main()
