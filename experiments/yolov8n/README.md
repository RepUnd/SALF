# YOLOv8n thesis experiments

Run each command from the repository root using Python and the standard library. Each script prints its output directory under `runs/` and checks its computed results against the thesis.

| Experiment | Command | Output |
| --- | --- | --- |
| Table XIII, tile and buffer sweep | `python experiments/yolov8n/table_xiii.py` | 448 tile/capacity points and 14 minima with all tied tile sizes |
| Table XIV, lowest capacity preserving the 1 MiB minimum | `python experiments/yolov8n/table_xiv_capacity.py` | Threshold and result one KiB below it for each policy |
| Table XIV, layer-wise plateau and equal-budget comparison | `python experiments/yolov8n/table_xiv_layerwise.py` | Writeback capacity sweep, two baselines and per-operation tile and retention decisions |

## Tile and buffer sweeps

The first two scripts run the SALF partition selector on the bundled segment cost catalog. It contains the configuration ID, contiguous module range, external activation bytes and peak buffer bound of each candidate admitted at 2 MiB in the thesis research sweep (9,113 entries across two resolutions and 32 tile sizes). For smaller budgets, the selector checks capacity again and chooses a new partition at every tile size. Blank EMA and peak fields in `points.csv` indicate that no complete partition fits. All traffic values are Byte/frame.

To regenerate the segment costs from the bundled profiles, append `--rebuild` to either sweep command. This calls `run_salf.py` once per resolution and tile size and reuses its Stage 2 costs across budgets. The first run can take substantially longer at small tiles and high resolution. Both modes produce the same report format. [Research candidate catalog](table_xiii_candidates.csv.gz)

Table XIII tests 640 × 640 and 1088 × 1920 at seven budgets from 512 to 2048 KiB in steps of 256 KiB. The sweep tests every square tile side from 4 through 128 in steps of four. At 1 MiB the minimum is 7,752,320 Byte/frame at T20 for 640 × 640, and 42,001,152 Byte/frame at T16 for 1088 × 1920.

![Minimum activation EMA across seven buffer budgets at 640 × 640 and 1088 × 1920](figures/fig_37_minimum_activation_ema_with_tile_reselection.svg)

**Minimum activation EMA after tile reselection (Thesis Fig. 37).** Each point shows the minimum across 32 tested tile sizes. The two resolutions use separate vertical scales.

Table XIV first finds each policy's minimum EMA at 1,024 KiB. Lowering the budget can only remove candidates, so binary search over integer KiB finds the smallest capacity preserving that minimum. Every probe reselects both tile and partition. Mixed reaches its target at 985 KiB, Homo-IC at 985 KiB and Homo-II at 604 KiB. See `summary.json` for the minima and the results one KiB below each threshold.

## Layer-wise buffer sweep and equal-budget baselines

The third script expands the 640 × 640 INT8 profile into primitive operations in execution order. Channel splits are views. Each materializing operation searches full-width strips, full-height strips and square tiles with sides 8, 16, 20, 24, 28, 32, 64 and 128, clipped to its output geometry. Both baselines use the same per-operation tile schedule, 1 MiB Feature Map budget and separate 25 KiB accumulator budget. FM allocations are aligned to 32 bytes.

Writing back each operation produces 55,571,200 Byte/frame. The second baseline uses dynamic programming to choose which whole outputs to keep on chip until their last consumers. The live outputs and current operator workspace must fit together. This gives 22,611,200 Byte/frame. The script runs SALF at T20 and 1 MiB and compares its analytical traffic of 7,752,320 Byte/frame with both baselines, giving reductions of **86.05%** and **65.71%**. See `operations.json` for the chosen tiles, workspace, peak bytes, reads and writes. For the writeback baseline, the script also reselects each operation’s tile at all 16 sampled Feature Map capacities, spanning 16 KiB through 16 MiB. The first sampled budget matching the 1 MiB traffic is **37.5 KiB** (38,400 Byte). At the preceding sample of **32 KiB**, traffic is **55,686,400 Byte/frame**. At 16 and 24 KiB, some operations lack a feasible tile. See `writeback_sweep.json` for the selected tile or missing operation at each sample. The whole-output retention comparison uses only the 1 MiB budget.

![Lowest tested Feature Map budgets and external activation traffic for layer-wise writeback, Homo-IC, Homo-II and SALF](figures/fig_41_feature_map_capacity_and_activation_traffic_comparison.svg)

**Feature-map buffer capacity and activation traffic (Thesis Fig. 41).** The layer-wise bars show writeback at 37.5 KiB and 1,024 KiB. The separate whole-output retention result is 22.61120 MB/frame at 1,024 KiB.

## Fixed-budget overlap-policy comparison at 985 KiB

Reproduce the fixed-budget EMA comparison in thesis Table XIV from the repository root with the Python standard library.

```sh
python experiments/yolov8n/table_xiv.py
```

The script uses the bundled 640 × 640 profile and runs 32 square tile sizes from 4 × 4 to 128 × 128 in steps of four. At each size it calls `run_salf.py` once per policy. Mixed allows every registered overlap strategy. Homo-IC and Homo-II each admit only their corresponding uniform strategy for fusion candidates. All three searches retain the standalone module alternatives and independently select a complete partition under the same 985 KiB Feature Map buffer budget. Computing the tile costs on the first run takes longer. Subsequent runs can reuse the cost catalogs.

| Policy | Expected minimum external Feature Map reads + writes (Byte/frame) | Tile side(s) at the minimum |
| --- | ---: | --- |
| Mixed | 7,752,320 | 20 |
| Homo-IC | 8,028,800 | 20 |
| Homo-II | 8,070,400 | 20, 24, 28 |

The relative reduction uses Homo-IC as the baseline. Mixed saves 276,480 Byte/frame, or 100 × (8,028,800 − 7,752,320) / 8,028,800 = **3.44%**. The budget is an input to this comparison. Establishing the smallest budget requires a separate capacity sweep.

Each invocation prints its own directory under `runs/table_xiv/`. Open `points.csv` for the 96 outcomes, including infeasible partitions, or `comparison.json` for the minimum traffic and all tied tile sizes per policy. Each tile/policy subdirectory contains the single-run manifest and stage reports produced before completion or infeasibility. [Experiment settings](table_xiv_985kib.json)
