"""Read the results of a completed SALF analysis."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "demand_model"))
from salf.run_state import buffer_peak_label, load_completed_summary, peak_reserved_buffer_bytes


def format_traffic_table(rows, reads, writes):
    header = ("Segment", "Strategy", "Modules", "Read (Byte)", "Write (Byte)")
    footer = ("Total", "", "", f"{reads:,}", f"{writes:,}")
    widths = [max(map(len, column)) for column in zip(header, *rows, footer)]
    divider = "-+-".join("-" * width for width in widths)

    def format_row(row):
        return " | ".join(
            value.ljust(width) if index < 3 else value.rjust(width)
            for index, (value, width) in enumerate(zip(row, widths))
        )

    return [format_row(header), divider, *map(format_row, rows), divider, format_row(footer)]


def read_run_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path.name} is unreadable. Restore the original run or repeat the analysis.") from exc


def verification_hint(directory):
    if not directory.exists():
        return f"Directory does not exist: {directory}. Check the path printed after Results:."
    if not directory.is_dir():
        return f"{directory} is a file. Pass the run directory containing run_manifest.json."
    path = directory / "run_manifest.json"
    if not path.is_file():
        return f"No run_manifest.json in {directory}. Pass a single run directory printed after Results:."
    manifest = read_run_json(path)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        return "Unsupported run manifest. Inspect the run with the matching SALF version."
    status = manifest.get("status")
    if status == "running":
        return ("The run is marked running. Wait for the analysis to finish. "
                "If the process has stopped, rerun the analysis.")
    if status == "failed":
        reason = manifest.get("error") or manifest.get("error_type") or "No error detail recorded"
        return f"The analysis failed: {reason}. Review the analysis log before retrying."
    if status != "complete":
        return f"Unknown run status {status!r}. Check {path}."
    if not (directory / "summary.json").is_file():
        return "Completed run is missing summary.json. Restore the original run or repeat the analysis."
    return ("Could not verify summary.json against run_manifest.json. "
            "Use files from the same completed run or repeat the analysis.")


def report(directory):
    summary = load_completed_summary(directory)
    if summary is None:
        raise ValueError(verification_hint(directory))

    if "segments" in summary:
        shape = summary["input_shape"]
        rows = []
        reads = writes = 0
        for index, segment in enumerate(summary["segments"]):
            if summary["model_family"] == "local":
                modules = ", ".join(segment["modules"])
                strategy = "-"
            else:
                ic, ii = segment["d_ic"], segment["d_ii"]
                strategy = (f"dIC{ic}+dII{ii}" if ic and ii else
                            "All-IC" if ic else "All-II" if ii else "-")
                modules = ", ".join(f"M{i}" for i in segment["modules"])
            reads += segment["read_B"]
            writes += segment["write_B"]
            rows.append((f"s{index}", strategy, modules, f"{segment['read_B']:,}", f"{segment['write_B']:,}"))
    else:
        shape = read_run_json(directory / "profile.json")["input_shape"]
        ledger = read_run_json(directory / "stage3_stage4_cost_reconciliation.json")
        strategies = {}
        with (directory / "stage3_selected_segments.csv").open(encoding="utf-8", newline="") as stream:
            selected = list(csv.DictReader(stream))
        if [row["configuration_id"] for row in selected] != summary["stage3_selected_configuration_ids"]:
            raise ValueError("Selected segments disagree with the verified summary. Restore stage3_selected_segments.csv from the same run.")
        for row in selected:
            strategy = row["selected_overlap_policy"]
            if strategy == "IC_PREFIX_II":
                ic = int(row["d_ic"])
                ii = int(row["policy_layer_count"]) - ic
                if ic <= 0 or ii <= 0:
                    raise ValueError(f"Invalid hybrid depths for {row['segment_id']}")
                strategy = f"dIC{ic}+dII{ii}"
            elif strategy in ("IC", "II"):
                strategy = f"All-{strategy}"
            strategies[row["segment_id"]] = strategy
        rows = []
        reads = writes = 0
        for index, unit in enumerate(ledger["units"]):
            strategy = strategies.get(unit["unit_id"], "-")
            modules = ", ".join(f"M{i}" for i in unit["execution_modules"])
            read, write = unit["stage4_read_B"], unit["stage4_write_B"]
            reads += read
            writes += write
            rows.append((f"s{index}", strategy, modules, f"{read:,}", f"{write:,}"))
    capacity_kib = summary["fm_buffer_kib"] if "fm_buffer_kib" in summary else summary["fm_buffer_kb"]
    capacity = capacity_kib * 1024
    peak = peak_reserved_buffer_bytes(summary)
    total = summary["stage4_activation_ema_B"]
    lines = [
        f"{summary['model_name']} | input {shape[-2]}x{shape[-1]} | tile {summary['tile_h']}x{summary['tile_w']}",
        f"External Feature Map reads + writes: {total:,} Byte/frame",
        f"{buffer_peak_label(summary)}: {peak:,} / {capacity:,} Byte",
        f"Remaining at peak: {capacity - peak:,} Byte",
        "",
    ]
    if reads + writes != total:
        raise ValueError("Segment reads and writes disagree with the verified frame total. Check the segment data from this run.")
    lines.append("External Feature Map traffic per frame")
    lines.extend(format_traffic_table(rows, reads, writes))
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
    except FileNotFoundError as exc:
        parser.exit(1, f"Missing run file: {exc.filename}. Restore it from the same completed run.\n")
    except PermissionError as exc:
        parser.exit(1, f"Access denied: {exc.filename}. Check the file permissions.\n")
    except (KeyError, TypeError, IndexError) as exc:
        parser.exit(1, f"Unexpected run data ({exc}). Check the run files and SALF version.\n")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Cannot inspect run: {exc}\n")


if __name__ == "__main__":
    main()
