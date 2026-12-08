# SALF

Segment-Aware Layer Fusion (SALF) evaluates layer fusion for convolutional neural networks under a feature-map buffer budget. Given a model profile, tile geometry and hardware assumptions, SALF screens the graph, evaluates candidate fusion strategies, selects a partition and replays its execution plan to estimate external activation reads and writes per frame and peak feature-map buffer use.

## Models

| Model | Analysis included in this release | Inputs and examples |
| --- | --- | --- |
| YOLOv8n | Stage 1–4, from module screening through raw Detect head replay | [Model guide](models/yolov8n/README.md) · [Resolution profiles](models/yolov8n/profiles/) · [Hardware configuration](models/yolov8n/yolov8n_200mhz.json) |

## Set up the analysis environment

From the repository root, use either Conda or Python's built-in virtual environment. Running SALF with the bundled profiles uses only the Python standard library.

**Conda** (provides Python as part of the environment)

```bash
conda create -n salf --override-channels -c conda-forge python=3.13.2 pip
conda activate salf
```

**Linux venv** (requires Python 3.13 on the host)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

**Native Windows CMD** (core analysis, Python 3.13)

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -m unittest discover -s tests
python run_salf.py --model yolov8n --resolution 640x640 --tile-h 20 --tile-w 20 --fm-buffer-kb 1024 --out-dir runs/640_t20_b1024
```

The [compatibility workflow](.github/workflows/compatibility.yml) tests the reference cases, concurrent output locking and profile export on Ubuntu and native Windows. Check the run for the commit you use.

To check the active environment against all three reference cases, run `python -m unittest discover -s tests`. Generating a new profile from weights uses a separate Python 3.10 environment. [YOLOv8n profile export instructions](models/yolov8n/README.md#export-a-profile-for-another-resolution)

## Run an analysis

From the repository root with Python 3.13, run the YOLOv8n reference example using the bundled 640 × 640 profile, a 20 × 20 tile and a 1 MiB buffer.

```bash
python run_salf.py --model yolov8n --resolution 640x640 --tile-h 20 --tile-w 20 --fm-buffer-kb 1024 --out-dir runs/640_t20_b1024
```

Read `runs/640_t20_b1024/summary.json` for the selected configurations, activation traffic and peak buffer use. The default EMA analysis applies no FPS threshold. Each model guide documents its supported inputs, dependencies and reference results.

## Inspect a saved run

From the repository root, pass the output directory of a completed analysis.

```bash
python inspect_run.py runs/640_t20_b1024
```

The report shows input and tile dimensions, per-frame activation traffic, remaining FM capacity at peak occupancy, and the execution units with their module IDs and external reads and writes. It reads the saved files and checks that the unit traffic adds up to the verified frame total.
