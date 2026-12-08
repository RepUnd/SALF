# SALF

Segment-Aware Layer Fusion (SALF) evaluates layer fusion for convolutional neural networks under a feature-map buffer budget. Given a model profile, tile geometry and hardware assumptions, SALF screens the graph, evaluates candidate fusion strategies, selects a partition and replays its execution plan to estimate external activation traffic, peak buffer use and throughput.

## Models

| Model | Analysis included in this release | Inputs and examples |
| --- | --- | --- |
| YOLOv8n | Stage 1–4, from module screening through raw Detect head replay | [Model guide](models/yolov8n/README.md) · [Resolution profiles](models/yolov8n/profiles/) · [Hardware configuration](models/yolov8n/yolov8n_200mhz.json) |

## Run an analysis

From the repository root on Linux with Python 3.13, run the YOLOv8n reference example using the bundled 640 × 640 profile, a 16 × 16 tile and a 1 MiB buffer.

```bash
python3 run_salf.py --out-dir runs/reference
```

Read `runs/reference/summary.json` for the selected configurations, activation traffic and modeled cycles. Each model guide documents its supported inputs, dependencies and reference results.
