"""Shared inputs and partition selection for the YOLOv8n thesis sweeps."""
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demand_model"))
from salf.run_state import load_completed_summary
from models.yolov8.yolov8n.analysis.pipeline import NoFeasiblePartition, select_partition

TILES = range(4, 129, 4)
MODULE_COUNT = 23


def experiment_directory(name):
    parent = ROOT / "runs" / name
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    print(f"Experiment directory: {directory}", flush=True)
    return directory


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_point(config, tile, policy, directory):
    command = [
        sys.executable, str(ROOT / "run_salf.py"),
        "--model", "yolov8n", "--resolution", config["resolution"],
        "--tile-h", str(tile), "--tile-w", str(tile),
        "--fm-buffer-kib", str(config["buffer_kib"]),
        "--overlap-policy", policy, "--out-dir", str(directory),
    ]
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if run.returncode:
        manifest = directory / "run_manifest.json"
        if manifest.exists():
            state = json.loads(manifest.read_bytes())
            if state.get("status") == "failed" and state.get("error_type") == "NoFeasiblePartition":
                return {"status": "infeasible", "ema_B_per_frame": None, "peak_reserved_B": None}
        raise RuntimeError(f"{directory.name}: {run.stderr.strip()}")
    summary = load_completed_summary(directory)
    if summary is None:
        raise RuntimeError(f"Unverified summary in {directory}")
    return {"status": "complete", "ema_B_per_frame": summary["stage4_activation_ema_B"],
            "peak_reserved_B": summary["stage4_peak_reserved_buffer_B"]}


def catalogs(resolution, root, rebuild):
    """Get additive segment costs, independent of the subsequent buffer budget."""
    if rebuild:
        result = {}
        for tile in TILES:
            directory = root / resolution / f"t{tile}"
            print(f"Building {resolution} T{tile} catalog", flush=True)
            analyze_point(dict(resolution=resolution, buffer_kib=2048), tile, "mixed", directory)
            options = json.loads((directory / "stage2.json").read_bytes())
            result[tile] = options
        return result

    path = Path(__file__).with_name("table_xiii_candidates.csv.gz")
    result = {tile: [] for tile in TILES}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["resolution"] == resolution:
                result[int(row["tile"])].append(dict(
                    configuration_id=row["configuration_id"],
                    modules=list(range(int(row["first_module"]), int(row["last_module"]) + 1)),
                    peak_B=int(row["peak_B"]), ema_B=int(row["ema_B"]),
                ))
    return result


def search(grid, budget_kib):
    rows = []
    for tile, options in grid.items():
        try:
            selected = select_partition(options, MODULE_COUNT, budget_kib * 1024)
        except NoFeasiblePartition:
            rows.append(dict(tile=tile, ema_B=None, peak_B=None))
            continue
        ema = sum(r["ema_B"] if "ema_B" in r else r["read_B"] + r["write_B"] for r in selected)
        rows.append(dict(tile=tile, ema_B=ema, peak_B=max(r["peak_B"] for r in selected)))
    costs = [r["ema_B"] for r in rows if r["ema_B"] is not None]
    best = min(costs, default=None)
    ties = [r["tile"] for r in rows if best is not None and r["ema_B"] == best]
    return best, ties, rows
