# YOLOv8n

Analyze layer fusion for a recorded YOLOv8n graph from Stage 1 screening to Stage 4 event replay. The example selects a complete module partition for minimum activation traffic among admitted candidates under the FM capacity constraint.

## Model citation

YOLOv8n is the nano object detector in the Ultralytics YOLOv8 family. When reporting SALF results for this model, cite the upstream software alongside the SALF analysis.

Glenn Jocher, Ayush Chaurasia, and Jing Qiu (2023). *Ultralytics YOLOv8*, version 8.0.0. [Software repository](https://github.com/ultralytics/ultralytics) · [Official citation and BibTeX](https://docs.ultralytics.com/models/yolov8/#citations-and-acknowledgments)

## Python environments and dependencies

| Workflow | Reference environment | Packages |
| --- | --- | --- |
| Stage 1–4 from a bundled JSON, including the reference tests | Linux, Python 3.13.2 | Python standard library. The core `requirements.txt` contains only comments. |
| Generate a new JSON from YOLOv8n weights | Linux x86-64, Python 3.10.14 | `requirements-profile.txt` pins PyTorch, torchvision, Ultralytics, NumPy and OpenCV. |

Activate the core analysis environment and run the commands below from the repository root. [Conda and venv setup](../../README.md#set-up-the-analysis-environment)

## Run the reference example

```bash
python run_salf.py --model-dir models/yolov8n --profile models/yolov8n/profiles/yolov8n_640_640_fused.json --tile-h 20 --tile-w 20 --fm-buffer-kb 1024 --out-dir runs/640_t20_b1024
```

The default profile is 640 × 640. The CLI defaults to a 16 × 16 tile when both tile options are omitted. The hardware configuration in `models/yolov8n/yolov8n_200mhz.json` models INT8, 6144 MAC/cycle at 200 MHz and 3.2 GB/s effective DRAM bandwidth. Compute and DRAM efficiency factors are both 1.0. The output boundary is the three raw Detect heads, before decoding and NMS.

The [profile parser](parse_yolo_log.py) reads the detailed YOLO layer records. The [profile summary](yolo_profile_summary.py) uses those records to calculate the layer-wise DRAM baseline.

## Module map

The IDs in the report follow the top-level module indices in the recorded YOLOv8n graph. For example, the 640 × 640, T20 reference run groups M0 through M4 into segment `s0`, in the order Conv, Conv, C2f, Conv, C2f. The run's `profile.json` records each module's ID, name, type and tensor shapes.

| Module type | IDs |
| --- | --- |
| Conv | M0, M1, M3, M5, M7, M16, M19 |
| C2f | M2, M4, M6, M8, M12, M15, M18, M21 |
| SPPF | M9 |
| Upsample | M10, M13 |
| Concat | M11, M14, M17, M20 |
| Detect | M22 |

## Change an input

| Input | Option | Meaning |
| --- | --- | --- |
| Model | `--model-dir models/yolov8n` | Select the bundled YOLOv8n pipeline (default). |
| Resolution | `--resolution HxW` | Select a bundled profile by effective input height and width after padding. |
| Custom profile | `--profile PATH` | Load layer shapes and dependencies for that input geometry. The recorded `dummy_input_shape` gives the actual NCHW shape. |
| FM buffer | `--fm-buffer-kb N` | Capacity in KiB. 1024 KiB is 1 MiB. |
| Tile geometry | `--tile-h H --tile-w W` | Positive integer tile height and width. A parameter combination may have no admitted complete partition. |

The profiles under `models/yolov8n/profiles/` have effective input sizes (height × width) of 224 × 224, 320 × 320, 640 × 640, 736 × 1280 and 1088 × 1920. The last two profiles record padded heights. A new resolution requires a corresponding detailed YOLOv8n profile. The recorded weight path is profiler provenance. Running the analysis requires only the JSON.

```bash
python run_salf.py --model-dir models/yolov8n --resolution 320x320 --tile-h 20 --tile-w 20 --fm-buffer-kb 1536 --out-dir runs/320_t20_b1536
```

## Export a profile for another resolution

Use a local YOLOv8n checkpoint and specify the effective tensor height and width after any padding. The exporter runs a forward pass with a zero tensor and records layer geometry and graph dependencies. You can reuse the JSON across buffer and tile experiments at that resolution.

Create a separate exporter environment with Python 3.10. The reference export used PyTorch 1.12.1, torchvision 0.13.1, NumPy 1.26.4 and the Ultralytics 8.4.14 source checkout at commit `7879f34d8e36d2ce38164ef8bbc23a5f225ab6ea`. The cross-platform exporter uses the same Ultralytics release with CPU wheels for PyTorch 2.8.0 and torchvision 0.23.0. CI compares the exported layer records and dependencies with the reference profile.

```bash
python3.10 -m venv .venv-profile
.venv-profile/bin/python -m pip install -r requirements-profile.txt
```

```bash
.venv-profile/bin/python run_salf.py --model-dir models/yolov8n --weights /path/to/yolov8n.pt --resolution 320x320 --export-profile runs/profiles/320.json
python run_salf.py --model-dir models/yolov8n --profile runs/profiles/320.json --tile-h 20 --tile-w 20 --fm-buffer-kb 1536 --out-dir runs/exported_320
```

In native Windows CMD, use the Windows interpreter paths for the export environment. Run the final analysis command with the activated Python 3.13 environment.

```bat
py -3.10 -m venv .venv-profile
.venv-profile\Scripts\python.exe -m pip install -r requirements-profile.txt
.venv-profile\Scripts\python.exe run_salf.py --model-dir models/yolov8n --weights C:\models\yolov8n.pt --resolution 320x320 --export-profile runs\profiles\320.json
python run_salf.py --model-dir models/yolov8n --profile runs\profiles\320.json --tile-h 20 --tile-w 20 --fm-buffer-kb 1536 --out-dir runs\exported_320
```

## Results

For YOLOv8n's vertical tile traversal, both IC and II reuse overlapping rows within a column of tiles. When traversal moves to the next column, IC recomputes the overlap and II reuses it on chip. [IC and II notation](../../README.md#reading-the-segment-table)

Compare candidate partitions by their external activation reads and writes per frame and check that peak FM usage fits the buffer budget. The detailed `summary.json` records `stage4_fps`, calculated by dividing the configured clock rate in Hz by the estimated cycles per frame. The cycle estimate depends on the compute array, memory bandwidth and schedule. Measuring throughput on a specific accelerator requires a separate hardware evaluation.

| Effective input, tile, buffer | Stage 4 activation reads + writes (B) | Peak FM usage (B) | Modeled cycles |
| --- | ---: | ---: | ---: |
| 640 × 640, 20 × 20, 1024 KiB | 7,752,320 | 1,044,992 | 1,719,968 |
| 640 × 640, 16 × 16, 1024 KiB | 8,047,360 | 1,031,168 | 1,780,154 |
| 320 × 320, 20 × 20, 1536 KiB | 1,812,800 | 1,320,990 | 380,231 |

| Stage | Outputs in the chosen run directory |
| --- | --- |
| 1. Screen the graph | `profile.json`, `module_screening.json`, `structural_screening_candidates.json` |
| 2. Evaluate candidates and strategies | `stage2_strategy_configurations.csv`, `lifetime_alignment.json` |
| 3. Select the partition | `stage3_selected_segments.csv` |
| 4. Replay the execution plan | `stage4_execution_plan.json`, `stage4_event_replay.json`, `stage3_stage4_cost_reconciliation.json` |

For a completed run, check `run_manifest.json` for status `complete` and read `summary.json`. Look for `stage4_plan_roundtrip_identical`, `stage3_stage4_cost_reconciliation_pass` and `behavior_validation_pass`. EMA counts external activation traffic. Cycles and FPS come from the analytical scheduler. RTL frame simulation and physical timing use separate measurements.

The analysis generates a reusable lifetime catalog under `CNN/Experiment/Demand_Model/salf/flat_op/results/`. This directory and `runs/` are ignored by Git.

Run the end-to-end checks with `python -m unittest discover -s tests`.
