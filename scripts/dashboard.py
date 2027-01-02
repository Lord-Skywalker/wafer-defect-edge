"""Offline WM-811K dashboard. Run from the repository root in WSL2:

~/wafer-venv/bin/python -m streamlit run scripts/dashboard.py --server.address localhost --server.headless true --browser.gatherUsageStats false
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
from matplotlib import colormaps
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
METRICS = ROOT / "outputs/metrics"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def model():
    path = (ROOT / "outputs/onnx/wafer_edge_cam.onnx").resolve(strict=True)
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


@st.cache_data
def validation_rows():
    rows = pd.read_csv(DATA / "metadata.csv")
    return rows.loc[rows.split == "val"]


def predict(wafer):
    session = model()
    x = np.stack([wafer == i for i in range(3)]).astype(np.float32)[None]
    logits, cams = session.run(["logits", "cam"], {session.get_inputs()[0].name: x})
    pred = int(logits[0].argmax())
    confidence = 1 / np.exp(logits[0] - logits[0, pred]).cumsum()[-1]
    return pred, confidence, cams[0, pred]


def wafer_images(wafer, cam):
    colors = np.array([[241, 245, 249], [15, 107, 115], [255, 158, 55]], dtype=np.uint8)
    raw = colors[wafer]
    heat = np.asarray(Image.fromarray(cam).resize(wafer.shape[::-1], Image.Resampling.BILINEAR))
    inside = wafer > 0
    values = heat[inside]
    scaled = (values - values.min()) / max(np.ptp(values), 1e-8)
    masked = np.empty_like(raw)
    masked[:] = colors[0]
    masked[inside] = colormaps["inferno"](scaled, bytes=True)[:, :3]
    return [Image.fromarray(img).resize((384, 384), Image.Resampling.NEAREST)
            for img in (raw, masked)]


def inspection():
    labels = read_json(DATA / "label_map.json")
    rows = validation_rows()
    st.caption("Validation only · Calibrated FP32 ONNX · CPU inference")
    a, b, c = st.columns(3)
    names = sorted(labels, key=labels.get)
    pattern = a.selectbox("Reference pattern", names, index=names.index("Scratch"))
    subset = rows[rows.label == pattern]
    lot = b.selectbox("Lot", subset.lot_name.unique())
    index = c.selectbox("Wafer · dataset row", subset.index[subset.lot_name == lot].tolist())
    wafer = np.load(DATA / "wafer_maps.npy", mmap_mode="r")[index]
    pred, confidence, cam = predict(wafer)
    name = names[pred]
    raw, heat = wafer_images(wafer, cam)
    left, middle, right = st.columns([1, 1, 1.35], gap="medium")
    left.image(raw, caption="64 × 64 input · Teal pass · Orange fail", width="stretch")
    middle.image(heat, caption="Masked CAM · Brighter means stronger relative evidence", width="stretch")
    with right:
        st.metric("Predicted pattern", name, border=True)
        st.progress(float(confidence), text=f"Confidence {confidence:.2%}")
        if confidence < 0.75:
            st.warning("Manual review · Below the C++ default of 75%")
        elif name == "none":
            st.info("Auto-accepted as clean at the 75% default")
        else:
            st.info("Flagged as defective at the 75% default")
        if name != pattern:
            st.warning(f"Prediction differs from reference label {pattern}.")
    knowledge = read_json(ROOT / "config/defect_knowledge.json")
    entry = knowledge["patterns"][name]
    source = knowledge["sources"][entry["source"]]
    with st.container(border=True):
        st.subheader(entry["question"])
        st.write(entry["check"], entry["evidence"])
        st.caption(f"Root cause unconfirmed · [{source['title']}]({source['url']})")


def yield_analytics():
    classes = pd.read_csv(METRICS / "yield_by_class.csv")
    lots = pd.read_csv(METRICS / "lot_yield_summary.csv")
    passed, failed = classes.passing_dies.sum(), classes.failing_dies.sum()
    st.caption("All labeled wafers · Original die counts before resizing · Background excluded")
    a, b, c, d = st.columns(4)
    a.metric("Wafers", f"{classes.wafers.sum():,}", border=True)
    b.metric("Lots", f"{len(lots):,}", border=True)
    c.metric("Pooled die yield", f"{passed / (passed + failed):.3%}", border=True)
    d.metric("Failing dies", f"{failed:,}", border=True)
    charts = {"Wafer Pareto": "defect_pareto", "Failing-die Pareto": "failing_die_pareto",
              "Yield by pattern": "yield_by_class"}
    view = st.radio("Analysis", list(charts), horizontal=True)
    st.image(str(METRICS / f"{charts[view]}.png"), width="stretch")
    st.caption("Pareto charts exclude none. Counts describe observed failures, not confirmed causes.")
    with st.expander("Class totals"):
        st.dataframe(classes, hide_index=True)
    st.subheader("Lot yield · Lowest first")
    a, b = st.columns(2)
    minimum = a.number_input("Minimum labeled wafers per lot", min_value=1, value=10)
    search = b.text_input("Find lot")
    matches = lots[(lots.wafers >= minimum) & lots.lot_name.str.contains(search, case=False, regex=False)]
    st.dataframe(matches.sort_values("die_yield_pct"), hide_index=True, height=300)


def monitoring():
    report = read_json(METRICS / "spc_report_v2.json")
    val, test = report["val_lots"], report["test_lots"]
    st.caption("Saved SPC results · Model-estimated wafer defect signal · Lot order is not verified chronology")
    a, b, c = st.columns(3)
    a.metric("Validation baseline", f"{val['p_bar_val']:.2%}", border=True)
    b.metric("Test lots · ≥10 wafers", f"{test['filtered_lots_ge_10']:,}", border=True)
    c.metric("Above Laney upper limit", f"{test['laney_p_prime_chart']['ooc_upper_rate']:.2%}", border=True)
    st.image(str(METRICS / "spc_drift_monitor_v2.png"), width="stretch")
    sim = report["stationary_monte_carlo"]
    shift = sim["results"]["shift_plus_2pct"]
    st.info(f"Simulated +2 percentage point shift · Detection within 10 windows of {sim['window_size']} wafers "
            f"was {shift['p_chart']['frac_detected_within_10']:.1%} for the p-chart and "
            f"{shift['ewma']['frac_detected_within_10']:.1%} for EWMA.")
    st.subheader("Validation review workload")
    routing = read_json(METRICS / "defect_escape_analysis.json")
    st.caption(f"Selected threshold {routing['selected_threshold']:.0%} under a "
               f"{routing['max_review_pct']:g}% review budget · C++ default remains 75%")
    st.dataframe(pd.DataFrame(routing["sweep"]).round(3), hide_index=True)
    st.subheader("Manual review queue")
    upload = st.file_uploader("Local C++ telemetry · JSONL", type="jsonl")
    if upload is not None:
        fields = ["lot_id", "wafer_idx", "pred_class", "confidence", "quarantined"]
        try:
            logs = pd.read_json(upload, lines=True, dtype=False)[fields]
            if not pd.api.types.is_bool_dtype(logs.quarantined):
                raise ValueError
        except (KeyError, ValueError, TypeError):
            st.error("Expected C++ telemetry with boolean quarantine flags and wafer identifiers.")
            return
        queue = logs[logs.quarantined]
        st.caption(f"{len(queue):,} quarantined of {len(logs):,} records · LOT-0001 is a fixture placeholder.")
        st.dataframe(queue, hide_index=True)


def main():
    st.set_page_config(page_title="Wafer inspection", layout="wide")
    st.title("Wafer inspection & yield")
    st.caption("WM-811K   /   Offline manufacturing analysis")
    tabs = st.tabs(["Wafer Inspection", "Yield Analytics", "Process Monitoring"])
    for tab, draw in zip(tabs, (inspection, yield_analytics, monitoring)):
        with tab:
            try:
                draw()
            except FileNotFoundError as exc:
                st.warning(f"Missing local artifact — {exc.filename}")


if __name__ == "__main__":
    main()
