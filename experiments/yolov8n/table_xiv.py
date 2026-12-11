"""Reproduce the Table XIV policy comparison at a common 985 KiB budget."""
import csv
import json
from pathlib import Path
import tempfile

from sweep import ROOT, analyze_point


def main():
    config = json.loads(Path(__file__).with_name("table_xiv_985kib.json").read_bytes())
    output = ROOT / "runs" / "table_xiv"
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="985kib-", dir=output))
    print(f"Experiment directory: {root}", flush=True)
    points = []
    with (root / "points.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["tile", "policy", "status", "ema_B_per_frame", "peak_reserved_B"])
        writer.writeheader()
        stream.flush()
        for tile in config["tile_sides"]:
            print(f"Analyzing {tile} x {tile} tiles", flush=True)
            for policy in config["policies"]:
                result = analyze_point(config, tile, policy, root / f"t{tile}_{policy}")
                point = dict(tile=tile, policy=policy, **result)
                points.append(point)
                writer.writerow(point)
            stream.flush()
    minima = {}
    for policy in config["policies"]:
        feasible = [p for p in points if p["policy"] == policy and p["status"] == "complete"]
        if not feasible:
            raise RuntimeError(f"No complete partition for {policy} at any tested tile size")
        best = min(p["ema_B_per_frame"] for p in feasible)
        tied_tiles = [point["tile"] for point in feasible if point["ema_B_per_frame"] == best]
        minima[policy] = dict(ema_B_per_frame=best, tiles=tied_tiles)
    baseline = minima["homo-ic"]["ema_B_per_frame"]
    mixed = minima["mixed"]["ema_B_per_frame"]
    saved = baseline - mixed
    percent = 100 * saved / baseline
    report = dict(configuration=config, minima=minima, saved_B_per_frame=saved, reduction_percent=percent)
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for policy, row in minima.items():
        print(f"{policy}: {row['ema_B_per_frame']:,} bytes/frame at tiles {row['tiles']}")
    print(f"Mixed vs Homo-IC: {saved:,} bytes/frame ({percent:.2f}%)")
    if (mixed, baseline, minima["homo-ii"]["ema_B_per_frame"]) != (7_752_320, 8_028_800, 8_070_400):
        raise SystemExit("Computed minima differ from the thesis reference.")


if __name__ == "__main__":
    main()
