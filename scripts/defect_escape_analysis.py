"""Validation-only quarantine sweep for the calibrated FP32 C++ runner model."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import f1_score, recall_score

DATA = Path("data/processed")
MODEL = Path("outputs/onnx/wafer_edge_cam.onnx")
OUT = Path("outputs/metrics")
THRESHOLDS = (0.0, 0.70, 0.75, 0.80, 0.90, 0.95, 0.99)


def validation_predictions():
    meta = pd.read_csv(DATA / "metadata.csv", usecols=["split", "label_id"])
    val = meta.loc[meta.split == "val"]
    maps = np.load(DATA / "wafer_maps.npy", mmap_mode="r")
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    batches = []
    for start in range(0, len(val), 64):
        batch = maps[val.index[start:start + 64]]
        x = np.stack([batch == i for i in range(3)], axis=1).astype(np.float32)
        batches.append(session.run(["logits"], {name: x})[0])
    logits = np.concatenate(batches)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    confidence = 1.0 / exp.cumsum(axis=1)[:, -1]
    return val.label_id.to_numpy(), logits.argmax(axis=1), confidence


def sweep(truth, pred, confidence, none_id):
    clean = truth == none_id
    predicted_clean = pred == none_id
    rows = []
    for threshold in THRESHOLDS:
        review = confidence < threshold
        escapes = (~clean & predicted_clean & ~review).sum()
        rejects = (clean & ~predicted_clean & ~review).sum()
        rows.append({
            "threshold": threshold,
            "escapes": int(escapes),
            "escape_pct": float(100 * escapes / (~clean).sum()),
            "false_rejects": int(rejects),
            "false_reject_pct": float(100 * rejects / clean.sum()),
            "reviews": int(review.sum()),
            "review_pct": float(100 * review.mean()),
        })
    return rows


def select_threshold(rows, budget):
    eligible = [r for r in rows if r["review_pct"] <= budget]
    return min(eligible, key=lambda r: (r["escapes"], r["false_rejects"], r["reviews"]))


def plot_tradeoff(rows, selected):
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, metric, title in zip(axes, ["escape_pct", "false_reject_pct"],
                                 ["Escapes / defective wafers", "False rejects / clean wafers"]):
        ax.plot(df.review_pct, df[metric], "o-", color="#247b93")
        ax.scatter(selected["review_pct"], selected[metric], color="#c45120",
                   zorder=3, label=f"Selected threshold {selected['threshold']:.2f}")
        ax.set(title=title, xlabel="Wafers sent to review (%)", ylabel="Rate (%)")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Validation routing trade-offs • FP32 ONNX")
    fig.savefig(OUT / "defect_escape_tradeoff.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-review-pct", type=float, default=5.0)
    budget = parser.parse_args().max_review_pct
    if not 0 <= budget <= 100:
        parser.error("--max-review-pct must be between 0 and 100")

    labels = json.loads((DATA / "label_map.json").read_text())
    truth, pred, confidence = validation_predictions()
    rows = sweep(truth, pred, confidence, labels["none"])
    selected = select_threshold(rows, budget)
    recalls = recall_score(truth, pred, labels=list(labels.values()), average=None)
    report = {
        "split": "val",
        "model": str(MODEL),
        "wafers": len(truth),
        "clean": int((truth == labels["none"]).sum()),
        "defective": int((truth != labels["none"]).sum()),
        "pre_review_macro_f1": float(f1_score(truth, pred, average="macro")),
        "pre_review_recall": dict(zip(labels, recalls.tolist())),
        "routing": "Review below threshold. Reviewed wafers count toward denominators only for error rates.",
        "denominators": {"escape_pct": "defective", "false_reject_pct": "clean", "review_pct": "wafers"},
        "max_review_pct": budget,
        "selection": "Minimize escapes, then false rejects, then reviews within budget.",
        "selected_threshold": selected["threshold"],
        "sweep": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "defect_escape_analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_tradeoff(rows, selected)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
