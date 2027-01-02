"""Print the Markdown guide or a single JSONL telemetry record's investigation notes."""
import argparse
import json
from pathlib import Path

KNOWLEDGE = Path(__file__).resolve().parents[1] / "config" / "defect_knowledge.json"


def render(knowledge, record=None):
    patterns = knowledge["patterns"]
    lines = ["# Wafer defect investigation guide", ""]
    if record is not None:
        name = record["pred_class"]
        if name not in patterns:
            raise ValueError(f"Unknown pattern {name!r}")
        patterns = {name: patterns[name]}
        lines += [
            f"Wafer index {record['wafer_idx']} · Reported lot {record['lot_id']} · "
            f"Prediction {name} ({record['confidence']:.2%}) · "
            f"Quarantined {'yes' if record['quarantined'] else 'no'}", ""
        ]
    lines += [
        "**Root cause remains unconfirmed.** Confidence describes the predicted pattern. "
        "A CAM highlights model evidence and cannot identify the responsible process step.", "",
        "Start with the original die map. Exclude background and compare wafers of similar "
        "geometry. Verify lot identity before grouping records. The C++ fixture runner "
        "uses a placeholder lot ID (`LOT-0001`).", "",
        "WM-811K lacks the linked tool, inspection and retest records needed for these checks. "
        "Record missing evidence as unavailable. The questions below guide investigation "
        "and do not determine wafer disposition.", "",
    ]
    if record is None:
        lines += [
            "## How to use this guide", "",
            "From the repository root in WSL2, print notes for the first line of a C++ telemetry file with", "",
            "```bash",
            "~/wafer-venv/bin/python scripts/generate_investigation_report.py telemetry.jsonl --line 1",
            "```", "",
            "Omit the file to print the full guide. Edit `config/defect_knowledge.json` to update the entries.", ""
        ]
    for name, entry in patterns.items():
        source = knowledge["sources"][entry["source"]]
        lines += [
            f"## {name}", "", f"**{entry['question']}**", "",
            entry["check"], "", entry["evidence"], "",
            f"Background reading — [{source['title']}]({source['url']})", ""
        ]
    lines += [
        "## Evidence limits", "",
        "Dong et al. discuss clustering, deposition zones, edge etching and handling scratches. "
        "The GaAs study documents test-related false failures. The pattern-specific checks "
        "are proposed applications of those examples. Neither paper validates a causal "
        "mapping for these WM-811K predictions."
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", nargs="?", type=Path)
    parser.add_argument("--line", type=int, help="One-based JSONL line number (default 1)")
    args = parser.parse_args()
    if args.line is not None and (not args.telemetry or args.line < 1):
        parser.error("--line requires a telemetry file and a positive line number")
    record = None
    try:
        if args.telemetry:
            with args.telemetry.open(encoding="utf-8") as stream:
                for i, line in enumerate(stream, 1):
                    if i == (args.line or 1):
                        record = json.loads(line)
                        if not isinstance(record, dict) or type(record.get("quarantined")) is not bool:
                            raise ValueError("Expected a telemetry object with a boolean quarantined field")
                        break
                else:
                    raise ValueError("Requested telemetry line does not exist")
        print(render(json.loads(KNOWLEDGE.read_text(encoding="utf-8")), record))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
