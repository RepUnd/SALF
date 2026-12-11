# SALF

Segment-Aware Layer Fusion (SALF) evaluates layer fusion for convolutional neural networks under a feature-map buffer budget. Given a model profile, tile geometry and a Feature Map buffer capacity, SALF screens the graph, evaluates candidate fusion strategies, selects a partition and checks the selected segment boundaries to estimate external activation reads and writes per frame and peak feature-map buffer use.

For the equations behind external traffic, peak buffer and partition selection, see the [SALF calculation guide](demand_model/README.md).

## Models

YOLOv8n is the primary workload in the thesis. EDSR baseline ×2 and ResNet-50 provide complementary residual-network cases. To reproduce the YOLOv8n SALF analysis at 640 × 640 with a 20 × 20 tile and a 1 MiB Feature Map buffer, see the [reference commands](models/yolov8/yolov8n/README.md#run-the-reference-example) and [expected results](models/yolov8/yolov8n/README.md#results).

Reproduce the tile and buffer sweeps, overlap-policy thresholds and equal-budget layer-wise baselines in thesis Tables XIII–XIV with the [YOLOv8n experiment scripts](experiments/yolov8n/README.md).

| Evaluated model variant | Analysis included in this release | Inputs and examples |
| --- | --- | --- |
| Ultralytics YOLOv8n (nano object detector) | Stage 1–4, from module screening through raw Detect head traffic accounting | [Model guide](models/yolov8/yolov8n/README.md) · [640 × 640 reference profile](models/yolov8/yolov8n/profiles/yolov8n_640_640_fused.json) · [Other resolutions](models/yolov8/yolov8n/profiles/) · [Family support status](models/yolov8/README.md) |
| EDSR baseline ×2 (`r16f64x2`, 16 residual blocks, 64 feature channels) | INT8 module partitioning and analytical Feature Map traffic and buffer evaluation | [Model guide](models/edsr/edsr_x2/README.md) · [1080 × 1920 reference profile](models/edsr/edsr_x2/profiles/edsr_x2_1080x1920.json) · [Family support status](models/edsr/README.md) |
| Keras ResNet-50 (224 × 224 RGB input, 1,000-class classifier) | Endpoint-inclusive fusion of intact modules at 224 × 224 | [Model guide](models/resnet/resnet50/README.md) · [Reference profile](models/resnet/resnet50/profiles/resnet50_224x224.json) · [Family support status](models/resnet/README.md) |

Stage 1 records the model-specific structural candidates in a common `stage1.json` report. Each accepted candidate lists its modules and boundary tensors. EDSR ×2 enumerates intact module intervals; YOLOv8n applies its module and branch screening rules.

To add a custom model, follow the [declarative model example](models/README.md#add-a-declarative-model) to describe its operators, tensor connections and input channels in `model.json`. SALF uses this definition and the input resolution to build a profile you can analyze or export. [Profile preparation guide](models/README.md#model-profiling-workflow)

Before analysis, verify the tensor connections against the original model, especially the source of each input to an `Add` or `Concat`. Then follow the Stage 1 guide to run the structural precheck and inspect the boundary tensors of candidate fusion segments. [Stage 1 guide for custom models](demand_model/salf/stage1/README.md#check-a-custom-model-before-exporting-a-profile)

Built-in and local models use the [shared Stage 2 resource assessment](demand_model/segment_level/stage2/segment_resource_feasibility.py). Each model supplies its candidate strategies, external Feature Map traffic per frame and peak buffer requirement in bytes. Stage 2 compares the peak with the configured capacity, including an exact fit. YOLOv8n derives its costs from operation lifetimes and EDSR ×2 from its row schedule. Structural restrictions and partition selection still use each model's own rules.

## Set up the analysis environment

Run the commands from the repository root. Analysis with bundled profiles uses only the Python standard library. You can use an existing Python interpreter directly or create a separate environment.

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

**Run directly with an existing interpreter.** This works with the official Windows embeddable Python 3.13.2 distribution used to test the bundled profiles. If `python --version` works, you can use `python` for the commands below. Otherwise, replace the example path with the location of your extracted or installed `python.exe`:

```bat
set "SALF_PYTHON=C:\Path To\Python313\python.exe"
"%SALF_PYTHON%" --version
"%SALF_PYTHON%" models\check_profile.py --model-dir models/example_residual --resolution 32x48
"%SALF_PYTHON%" -m unittest discover -s tests
"%SALF_PYTHON%" run_salf.py --model-dir models/yolov8/yolov8n --resolution 640x640 --tile-h 20 --tile-w 20 --fm-buffer-kib 1024 --out-dir runs/640_t20_b1024
"%SALF_PYTHON%" inspect_run.py runs/640_t20_b1024
```

**Optional virtual environment with a full Python installation.** If `py -3.13 --version` works, run `py -3.13 -m venv .venv`. Alternatively, use the full installation's `python.exe`:

```bat
"C:\Path To\Full Python313\python.exe" -m venv .venv
.venv\Scripts\activate.bat
python --version
```

If Python reports `No module named venv`, follow the direct-run commands above.

The [compatibility workflow](.github/workflows/compatibility.yml) tests the reference cases, concurrent output locking and profile export on Ubuntu and native Windows. Check the run for the commit you use.

To check the active environment against the model reference cases, run `python -m unittest discover -s tests`. Install `requirements.txt` only when exporting a YOLOv8n profile from a `.pt` checkpoint, in a separate Python 3.10 environment. [YOLOv8n profile export instructions](models/yolov8/yolov8n/README.md#export-a-profile-for-another-resolution)

## Run an analysis and inspect the segments

From the repository root with Python 3.13, run the YOLOv8n example at 640 × 640 with a 20 × 20 tile and a 1 MiB buffer. The first command saves the results. The second reads that directory and prints the segment table.

```bash
python run_salf.py --model-dir models/yolov8/yolov8n --resolution 640x640 --tile-h 20 --tile-w 20 --fm-buffer-kib 1024 --out-dir runs/640_t20_b1024
python inspect_run.py runs/640_t20_b1024
```

Reusing a completed run directory archives its previous SALF reports and manifest under `run_history/` before writing the new analysis. The peak label identifies the reservation model; compare peaks under the same schedule.

For an existing run, use the second command with the directory printed after `Results:`. In `summary.json`, `stage4_activation_ema_B` gives external activation traffic in bytes/frame, `stage4_peak_reserved_buffer_B` gives the largest selected segment reservation in bytes, and `fm_buffer_kib` gives the capacity in KiB. Earlier field names `stage4_peak_live_buffer_B` and `fm_buffer_kb`, and the CLI spelling `--fm-buffer-kb`, remain supported.

Select any model with `--model-dir PATH`. The shortcuts `--model yolov8n` (default), `--model edsr_x2` and `--model resnet50` select the corresponding directories under `models/`. Each directory accepts `--resolution HEIGHTxWIDTH`, `--tile-h`, `--tile-w` and `--fm-buffer-kib`. To save a reusable model profile, replace the analysis options with `--export-profile FILE`. Use `--profile FILE` in place of `--resolution` to analyze it. Exported profiles share the SALF module, shape and dependency fields. YOLOv8n also carries detailed layer records for the specialized cost models.

```bash
python run_salf.py --model-dir models/edsr/edsr_x2 --resolution 1080x1920 --export-profile runs/profiles/edsr_x2.json
python run_salf.py --model-dir models/edsr/edsr_x2 --profile runs/profiles/edsr_x2.json --tile-h 112 --tile-w 112 --fm-buffer-kib 1024 --out-dir runs/edsr_reference
python inspect_run.py runs/edsr_reference
```

### Reading the segment table

| Notation | Meaning |
| --- | --- |
| `s0`, `s1`, … | Segment number in execution order for this run. Changing the configuration can change which modules belong to each segment. |
| `M0`, `M1`, … | Top-level module IDs in the built-in models. See the [YOLOv8n module map](models/yolov8/yolov8n/README.md#module-map) and [EDSR ×2 module guide](models/edsr/edsr_x2/README.md). Local models display the IDs from `model.json`, such as `stem`. |
| `All-II`, `All-IC` | Every convolution assigned an overlap strategy in that segment uses II or IC, respectively. |
| `dIC8+dII5` | The first eight strategy-bearing convolutions use IC and the next five use II. One module can contain several convolutions. |
| `-` in Strategy | No segment-level overlap strategy is listed for this execution unit. Its reads and writes count toward the frame total. |

SALF uses Falcon’s notation for handling overlap between tiles. The first letter describes overlap along the traversal track, and the second describes overlap across tracks. Both IC and II reuse along-track values on chip. Across tracks, IC recomputes the values and II reuses them on chip. [Chen et al., *Falcon*, Section II-A and Fig. 2](https://doi.org/10.1109/TVLSI.2024.3488042)

## AI assistance

OpenAI Codex assisted with code changes, testing, and documentation for SALF.

## License

The original SALF analysis software and experiment scripts are available for noncommercial research and teaching under the [SALF Research and Teaching License](LICENSE). For commercial licensing inquiries, contact Tai-En Chung through the [SALF repository](https://github.com/RepUnd/SALF/issues).

## Citation

If you use SALF in your research, please cite this software using [CITATION.cff](CITATION.cff) and report the release or commit used in your experiments.
