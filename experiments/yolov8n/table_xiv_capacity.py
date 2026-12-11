"""Find the lowest integer-KiB capacity preserving each 1 MiB EMA minimum."""
import argparse

from sweep import catalogs, experiment_directory, search, write_csv, write_json
from models.yolov8.yolov8n.analysis.pipeline import policy_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Compute segment costs from the bundled profile")
    args = parser.parse_args()
    root = experiment_directory("table_xiv_capacity")
    all_options = catalogs("640x640", root, args.rebuild)
    references = {"mixed": (7752320, 985), "homo-ic": (8028800, 985), "homo-ii": (8070400, 604)}
    summary, points = {}, []
    for policy in references:
        grid = {tile: policy_options(rows, policy) for tile, rows in all_options.items()}
        evaluated = {}

        def evaluate(budget):
            if budget not in evaluated:
                best, ties, rows = search(grid, budget)
                points.extend(dict(policy=policy, budget_KiB=budget, **row) for row in rows)
                evaluated[budget] = (best, ties)
            return evaluated[budget]

        target, reference_tiles = evaluate(1024)
        if target is None:
            raise ValueError(f"No complete partition for {policy} at 1 MiB")
        low, high = 0, 1024
        while high - low > 1:
            mid = (low + high) // 2
            if evaluate(mid)[0] == target:
                high = mid
            else:
                low = mid
        boundary_cost, boundary_tiles = evaluate(high)
        below_cost, below_tiles = evaluate(high - 1)
        if boundary_cost != target or (below_cost is not None and below_cost <= target):
            raise ValueError(f"Invalid threshold for {policy}")
        summary[policy] = dict(ema_B=target, tiles_at_1024=reference_tiles, minimum_KiB=high,
                               tiles_at_minimum=boundary_tiles, below_KiB=high-1,
                               below_ema_B=below_cost, below_tiles=below_tiles)
        print(policy, summary[policy])
    write_csv(root / "points.csv", points)
    write_json(root / "summary.json", summary)
    if any((summary[p]["ema_B"], summary[p]["minimum_KiB"]) != refs for p, refs in references.items()):
        raise SystemExit("Computed capacity thresholds differ from Table XIV.")


if __name__ == "__main__":
    main()
