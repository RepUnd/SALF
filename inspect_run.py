"""Read the results of a completed SALF analysis."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "CNN/Experiment/Demand_Model"))
from salf.run_state import load_completed_summary


def report(directory):
    summary = load_completed_summary(directory)
    if summary is None:
        raise ValueError(f"No verified completed run in {directory}. Check run_manifest.json.")

    shape = json.loads((directory / "profile.json").read_text(encoding="utf-8"))["input_shape"]
    ledger = json.loads((directory / "stage3_stage4_cost_reconciliation.json").read_text(encoding="utf-8"))
    selections = {key.split("|", 1)[0]: key for key in summary["stage3_selected_configuration_ids"]}
    capacity = summary["fm_buffer_kb"] * 1024
    peak = summary["stage4_peak_live_buffer_B"]
    total = summary["stage4_activation_ema_B"]
    lines = [
        f"{summary['model_name']} | input {shape[-2]}x{shape[-1]} | tile {summary['tile_h']}x{summary['tile_w']}",
        f"Activation EMA: {total:,} Byte/frame",
        f"Peak FM buffer: {peak:,} / {capacity:,} Byte",
        f"Remaining at peak: {capacity - peak:,} Byte",
        "",
        "Execution unit | Modules | FM read (Byte) | FM write (Byte)",
    ]
    reads = writes = 0
    for unit in ledger["units"]:
        name = unit["unit_id"]
        modules = ", ".join(f"M{i}" for i in unit["execution_modules"])
        read, write = unit["stage4_read_B"], unit["stage4_write_B"]
        reads += read
        writes += write
        lines.append(f"{selections.get(name, name)} | {modules} | {read:,} | {write:,}")
    if reads + writes != total:
        raise ValueError("Per-unit FM reads and writes disagree with the verified frame total.")
    lines.append(f"Frame total | | {reads:,} | {writes:,}")
    # A rerun can replace the ledger while this report is being assembled.
    current = load_completed_summary(directory)
    if current is None or current["run_id"] != summary["run_id"]:
        raise ValueError("The run changed while reading. Retry after it completes.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Output directory of a single SALF run")
    args = parser.parse_args()
    try:
        print(report(args.directory))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.exit(1, f"Cannot inspect run: {exc}\n")


if __name__ == "__main__":
    main()
