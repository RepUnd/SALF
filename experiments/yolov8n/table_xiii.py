"""Reproduce the Table XIII tile and capacity sweep at both input resolutions."""
import argparse

from sweep import catalogs, experiment_directory, search, write_csv, write_json

BUDGETS = range(512, 2049, 256)
REFERENCE = {
    "640x640": [
        (8275200, [4, 8, 12]), (8070400, [20, 24]), (7752320, [20]),
        (7752320, [20, 24]), (7251200, [4, 8]), (7251200, [4, 8, 12, 16]),
        (7251200, [4, 8, 12, 16, 20, 24]),
    ],
    "1088x1920": [
        (42203520, [4]), (42203520, [4, 8, 12, 16]), (42001152, [16]),
        (40581312, [24]), (40297344, [28]), (40013376, [32]), (38972160, [36]),
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Compute segment costs from the bundled profiles")
    args = parser.parse_args()
    root = experiment_directory("table_xiii")
    points, summary = [], []
    for resolution in REFERENCE:
        grid = catalogs(resolution, root, args.rebuild)
        for budget in BUDGETS:
            best, ties, rows = search(grid, budget)
            points.extend(dict(resolution=resolution, budget_KiB=budget, **row) for row in rows)
            summary.append(dict(resolution=resolution, budget_KiB=budget, ema_B=best, tiles=ties))
            print(resolution, budget, best, ties)
    write_csv(root / "points.csv", points)
    write_json(root / "summary.json", summary)
    expected = [pair for reference in REFERENCE.values() for pair in reference]
    if [(r["ema_B"], r["tiles"]) for r in summary] != expected:
        raise SystemExit("Computed minima or tied tiles differ from Table XIII.")


if __name__ == "__main__":
    main()
