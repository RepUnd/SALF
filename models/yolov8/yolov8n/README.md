# YOLOv8n

Analyze layer fusion for a recorded YOLOv8n graph from Stage 1 screening to Stage 4 boundary traffic accounting. The example selects a complete module partition for minimum activation traffic among admitted candidates under the FM capacity constraint.

The [profile builder](profiling/profile.py) prepares the input for the [analysis pipeline](analysis/pipeline.py). The `legacy/` directory contains validation and hardware accounting helpers from earlier research workflows.

## Model citation

YOLOv8n is the nano object detector in the Ultralytics YOLOv8 family. When reporting SALF results for this model, cite the upstream software alongside the SALF analysis.

Glenn Jocher, Ayush Chaurasia, and Jing Qiu (2023). *Ultralytics YOLOv8*, version 8.0.0. [Software repository](https://github.com/ultralytics/ultralytics) · [Official citation and BibTeX](https://docs.ultralytics.com/models/yolov8/#citations-and-acknowledgments)

## Python environments and dependencies

| Workflow | Reference environment | Packages |
| --- | --- | --- |
| Stage 1–4 from a bundled JSON, including the reference tests | Linux, Python 3.13.2 | Python standard library. Skip the package installation step. |
| Generate a new JSON from YOLOv8n weights | Linux x86-64, Python 3.10.14 | `requirements.txt` pins PyTorch, torchvision, Ultralytics, NumPy and OpenCV. |

Activate the core analysis environment and run the commands below from the repository root. [Conda and venv setup](../../../README.md#set-up-the-analysis-environment)

## Run the reference example

```bash
python run_salf.py --model-dir models/yolov8/yolov8n --profile models/yolov8/yolov8n/profiles/yolov8n_640_640_fused.json --tile-h 20 --tile-w 20 --fm-buffer-kib 1024 --out-dir runs/640_t20_b1024
```

The default profile is 640 × 640. The CLI defaults to a 16 × 16 tile when both tile options are omitted. The analysis uses INT8 Feature Maps (one Byte per element). The output boundary is the three raw Detect heads, before decoding and NMS.

The [profile parser](profiling/parse_yolo_log.py) reads the detailed YOLO layer records. The [profile summary](profiling/yolo_profile_summary.py) uses those records to calculate the layer-wise DRAM baseline.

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
| Model | `--model-dir models/yolov8/yolov8n` | Select the bundled YOLOv8n pipeline (default). |
| Resolution | `--resolution HxW` | Select a bundled profile by effective input height and width after padding. |
| Custom profile | `--profile PATH` | Load layer shapes and dependencies for that input geometry. The recorded `dummy_input_shape` gives the actual NCHW shape. |
| FM buffer | `--fm-buffer-kib N` | Capacity in KiB. 1024 KiB is 1 MiB. |
| Tile geometry | `--tile-h H --tile-w W` | Positive integer tile height and width. A parameter combination may have no admitted complete partition. |

The profiles under `models/yolov8/yolov8n/profiles/` have effective input sizes (height × width) of 224 × 224, 320 × 320, 640 × 640, 736 × 1280 and 1088 × 1920. The last two profiles record padded heights. A new resolution requires a corresponding detailed YOLOv8n profile. The recorded weight path is profiler provenance. Running the analysis requires only the JSON.

```bash
python run_salf.py --model-dir models/yolov8/yolov8n --resolution 320x320 --tile-h 20 --tile-w 20 --fm-buffer-kib 1536 --out-dir runs/320_t20_b1536
```

## Export a profile for another resolution

Use a local YOLOv8n checkpoint and specify the effective tensor height and width after any padding. The exporter runs a forward pass with a zero tensor and records layer geometry and graph dependencies. You can reuse the JSON across buffer and tile experiments at that resolution.

Create a separate exporter environment with Python 3.10. The reference export used PyTorch 1.12.1, torchvision 0.13.1, NumPy 1.26.4 and the Ultralytics 8.4.14 source checkout at commit `7879f34d8e36d2ce38164ef8bbc23a5f225ab6ea`. The cross-platform exporter uses the same Ultralytics release with CPU wheels for PyTorch 2.8.0 and torchvision 0.23.0. CI compares the exported layer records and dependencies with the reference profile.

```bash
python3.10 -m venv .venv-profile
.venv-profile/bin/python -m pip install -r requirements.txt
```

```bash
.venv-profile/bin/python run_salf.py --model-dir models/yolov8/yolov8n --weights /path/to/yolov8n.pt --resolution 320x320 --export-profile runs/profiles/320.json
python run_salf.py --model-dir models/yolov8/yolov8n --profile runs/profiles/320.json --tile-h 20 --tile-w 20 --fm-buffer-kib 1536 --out-dir runs/exported_320
```

In native Windows CMD, use the Windows interpreter paths for the export environment. Run the final analysis command with the activated Python 3.13 environment.

```bat
py -3.10 -m venv .venv-profile
.venv-profile\Scripts\python.exe -m pip install -r requirements.txt
.venv-profile\Scripts\python.exe run_salf.py --model-dir models/yolov8/yolov8n --weights C:\models\yolov8n.pt --resolution 320x320 --export-profile runs\profiles\320.json
python run_salf.py --model-dir models/yolov8/yolov8n --profile runs\profiles\320.json --tile-h 20 --tile-w 20 --fm-buffer-kib 1536 --out-dir runs\exported_320
```

## Results

For the tile, buffer, overlap-policy and layer-wise comparisons, see the [experiments for Tables XIII–XIV](../../../experiments/yolov8n/README.md).

For YOLOv8n's vertical tile traversal, both IC and II reuse overlapping rows within a column of tiles. When traversal moves to the next column, IC recomputes the overlap and II reuses it on chip. [IC and II notation](../../../README.md#reading-the-segment-table)

Chapter III of the thesis (v5) defines live activation payload in Eq. (7) by summing the sizes of distinct live regions at each execution step. Aliased views share an allocation. Eq. (8) takes the maximum over steps. For admission, SALF accounts for working storage and the overlap retained by the selected policy under serial lifetimes. Eq. (12) requires each configuration's storage upper bound `B_peak_high_B` to fit the Feature Map budget in Byte, including an exact fit.

For a complete serial partition, the reported capacity upper bound is the largest admitted segment bound. Eq. (14) selects the minimum sum of external activation reads and writes over complete covers. The reference solver resolves equal traffic by lexicographic order of the sorted configuration IDs. Appendix A, Eq. (A-3), separately describes additional DMA staging slots for an optional timed schedule.

| Input, tile, buffer | External reads + writes (Byte/frame) | Serial storage upper bound (Byte) |
| --- | ---: | ---: |
| 640 × 640, 20 × 20, 1024 KiB | 7,752,320 | 1,013,286 |
| 640 × 640, 16 × 16, 1024 KiB | 8,047,360 | 1,031,168 |
| 320 × 320, 20 × 20, 1536 KiB | 1,812,800 | 1,175,390 |

At 640 × 640 and T20, 165 of 180 segment configurations and all 23 standalone alternatives fit 1 MiB. The eight selected units match Table XXII. The first unit covers M0–M4 with ten leading IC convolutions. It reads 1,729,920 Byte and writes 409,600 Byte per frame.

| Stage | Outputs in the chosen run directory |
| --- | --- |
| 1. Screen the graph and identify segment boundaries | `profile.json`, `module_screening.json`, `stage1.json` |
| 2. Calculate each strategy's traffic and buffer reservation | `stage2.json` |
| 3. Select a complete partition within the capacity | `stage3.json` |
| 4. Check boundary dependencies and accumulate traffic in execution order | `stage4.json`, `summary.json` |

A completed run has status `complete` in `run_manifest.json`. Stage 4 sums the segment reads and writes and takes the largest segment reservation. The former analytical timing model counted concurrent reservations under a hardware-specific schedule. The peak values from the two models describe different schedules.

The analysis generates a reusable lifetime catalog under `demand_model/salf/flat_op/results/`. This directory and `runs/` are ignored by Git.

Run the end-to-end checks with `python -m unittest discover -s tests`.
